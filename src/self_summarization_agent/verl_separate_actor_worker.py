"""Head-free dual-clip PPO worker with globally token-weighted diagnostics."""
from functools import partial

import torch
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding

from self_summarization_agent.sparse_policy_head import packed_policy_indices
from self_summarization_agent.verl_interval_worker import IntervalActorRolloutRefWorker


def _policy_tokens(logprobs, data):
    mask, old, advantages = (data[key] for key in ("response_mask", "old_log_probs", "advantages"))
    if all(t.layout == torch.jagged and t.is_contiguous() for t in (logprobs, mask, old, advantages)):
        selected, predictors = packed_policy_indices(logprobs.offsets(), mask)
        return logprobs.values()[predictors], old.values()[selected], advantages.values()[selected]
    padded = no_padding_2_padding(logprobs, data)
    fields = data.select("response_mask", "old_log_probs", "advantages").to_padded_tensor()
    keep = fields["response_mask"].bool()
    return padded[keep], fields["old_log_probs"][keep], fields["advantages"][keep]


def fixed_advantage_ppo_loss(config, model_output, data, dp_group=None):
    clip_ratio_c = getattr(config, "clip_ratio_c", 3.0)
    if not clip_ratio_c > 1.0:
        raise ValueError("Dual-clip PPO requires clip_ratio_c > 1")
    clip_low = getattr(config, "clip_ratio_low", None)
    clip_high = getattr(config, "clip_ratio_high", None)
    clip_low = config.clip_ratio if clip_low is None else clip_low
    clip_high = config.clip_ratio if clip_high is None else clip_high
    logprobs, old, advantages = _policy_tokens(model_output["log_probs"], data)
    delta = (logprobs.float() - old.float()).clamp(-20., 20.)
    ratio = delta.exp()
    advantages = advantages.float()
    unclipped_losses = -ratio * advantages
    clipped_losses = -ratio.clamp(1 - clip_low, 1 + clip_high) * advantages
    ppo_losses = torch.maximum(unclipped_losses, clipped_losses)
    dual_clip_bound = -clip_ratio_c * advantages
    losses = torch.where(advantages < 0, torch.minimum(ppo_losses, dual_clip_bound), ppo_losses)
    denominator = data["batch_num_tokens"]
    scale = data["dp_size"] / denominator
    loss = losses.sum() * scale
    kl = -delta.detach().sum() * scale
    clip = (clipped_losses.detach() > unclipped_losses.detach()).float().sum() * scale
    dual_clip = ((ppo_losses.detach() > dual_clip_bound.detach()) & (advantages < 0)).float().sum() * scale
    return loss, {name: Metric(value=value.detach(), aggregation=AggregationType.SUM)
        for name, value in {"actor/pg_loss": loss, "actor/ppo_kl": kl,
                            "actor/pg_clipfrac": clip, "actor/pg_clipfrac_lower": dual_clip}.items()}


class SeparateCriticActorWorker(IntervalActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        self.actor.set_loss_fn(partial(fixed_advantage_ppo_loss, config=self.config.actor))
