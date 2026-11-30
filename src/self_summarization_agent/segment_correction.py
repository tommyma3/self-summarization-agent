"""Adjust GRPO only on trainable intervals following successful compaction."""
import json
import math
from pathlib import Path

from .config import CompactionValueConfig
from .separate_value import CRITIC_MANIFEST, sample_key
from .trainer import _prepare_policy_batch
from .value_model import VALUE_HEAD_FILENAME


def correct_grpo_batch(batch, values, ratio):
    """Calibrate both RMS measurements on the same post-compaction intervals."""
    initial = {}
    for sample, _ in batch.contributing:
        if sample.state_kind == "initial":
            initial[sample.rollout_id] = values[sample_key(sample)]
    deltas = {}
    base_squares = []
    for sample, advantage in batch.contributing:
        if sample.state_kind == "initial":
            continue
        if sample.state_kind != "post_compaction" or sample.rollout_id not in initial:
            raise ValueError("Expected a post-compaction interval with its original initial state")
        key = sample_key(sample)
        deltas[key] = initial[sample.rollout_id] - values[key]
        base_squares.append(advantage ** 2)
    count = len(deltas)
    base_rms = math.sqrt(sum(base_squares) / max(1, count))
    raw_rms = math.sqrt(sum(delta ** 2 for delta in deltas.values()) / max(1, count))
    scale = ratio * base_rms / raw_rms if raw_rms else 0.0
    if not math.isfinite(scale) or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite frozen critic prediction or correction scale")
    batch.advantages = [a + scale * deltas.get(sample_key(s), 0.0)
                        for s, a in zip(batch.flat_samples, batch.advantages, strict=True)]
    batch.contributing = [(s, a + scale * deltas.get(sample_key(s), 0.0))
                          for s, a in batch.contributing]
    return {"correction/intervals": count, "correction/grpo_rms": base_rms,
            "correction/applied_rms": scale * raw_rms, "correction/scale": scale}


def prepare_corrected_grpo_batch(groups, config, checkpoint):
    from .separate_value_trainer import SeparateValueTrainer

    batch = _prepare_policy_batch(groups, include_zero_advantage=True)
    source = Path(config.training.frozen_segment_critic).resolve()
    manifest = json.loads((source / CRITIC_MANIFEST).read_text())
    critic_config = CompactionValueConfig(**manifest["config"])
    if (critic_config.reward_profile != config.benchmark.reward_profile
            or not (source / VALUE_HEAD_FILENAME).is_file()
            or manifest["method"]["estimator"] not in {"compaction_mc_value", "compaction_gae_value"}):
        raise ValueError("Expected a fitted segment critic with the actor's reward profile")
    # Score before constructing Ray workers. Only exact cached interval prefixes enter the critic.
    critic_config.gpu_ids = []
    critic = SeparateValueTrainer(source, checkpoint, critic_config, dtype=config.model.dtype,
                                  device=f"cuda:{next(iter(config.training.gpu_ids), 0)}", activation_checkpointing=False,
                                  advantage_estimator=manifest["method"]["estimator"])
    eligible = [s for s, _ in batch.contributing]
    predictions, _ = critic.evaluate(eligible)
    values = {sample_key(s): v for s, v in zip(eligible, predictions, strict=True)}
    metrics = correct_grpo_batch(batch, values, config.training.segment_correction_rms_ratio)
    metrics.update({"correction/critic_identity": manifest["identity"], "correction/critic_path": str(source)})
    return batch, metrics
