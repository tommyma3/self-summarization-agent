import json
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from test_separate_value import tiny
from test_tito import FINISH, SEARCH, SUMMARY, TokenModel, runtime
from test_token_value import sample
from self_summarization_agent.config import HierarchicalValueConfig, load_train_config
from self_summarization_agent.hierarchical_value import decision_spans, hierarchical_rows, policy_advantages
from self_summarization_agent.rewards import VOLUNTARY_STOPPING
from self_summarization_agent.segment_returns import ordered_rollout_chains
from self_summarization_agent.separate_value import (
    ADVANTAGES, CRITIC_DIR, CRITIC_MANIFEST, FROZEN_TARGETS, atomic_json, digest, frozen_target_artifact,
    load_advantages, sample_key, validate_frozen_targets,
)
from self_summarization_agent.separate_value_trainer import SeparateValueTrainer
from self_summarization_agent.train_step import samples_from_rollout_rows
from self_summarization_agent.trajectory import build_rollout_native_training_cache
from self_summarization_agent.verl_ray_trainer import build_verl_value_actor_dataproto

METHOD = "hierarchical_gae_value"
PRESET = "configs/train/native_hierarchical_gae_voluntary_stopping.yaml"


def rollout(outputs, *, threshold=1, reward=1.0, **kwargs):
    rt = runtime(TokenModel(outputs), context_threshold_tokens=threshold, **kwargs)
    result = rt.run("q", "question")
    for record in result.trajectory_records:
        record["training_cache"] = build_rollout_native_training_cache(record["collection_tokens"])
    row = dict(query_id="q", rollout_index=0, policy_checkpoint_id="base", status=result.status,
               reward_profile=VOLUNTARY_STOPPING, trajectory_records=result.trajectory_records,
               turn_records=result.turn_records, turn_rewards={r["turn_id"]: reward for r in result.trajectory_records})
    samples = samples_from_rollout_rows([row], expected_checkpoint_id="base", retain_critic_only_states=True,
                                        reward_profile=VOLUNTARY_STOPPING)
    return row, samples, ordered_rollout_chains([row], samples, VOLUNTARY_STOPPING)


@pytest.mark.parametrize("low,high", [(0., 0.), (0.9, 1.), (0.5, 0.25), (1., 1.)])
def test_two_clocks_use_the_correct_successor(low, high):
    row, samples, chains = rollout([SEARCH, SUMMARY, SEARCH, SUMMARY, FINISH])
    before = deepcopy(row)
    cfg = replace(load_train_config(PRESET).training.value, gae_lambda=low, summary_gae_lambda=high)
    old = dict(zip(map(sample_key, samples), [[0.1, 0.2], [0.3, 0.4], [0.5]]))
    rows = hierarchical_rows(samples[::-1], chains, old, cfg)
    summary1 = (1 - high) * 0.4 + high
    assert rows[sample_key(samples[0])]["target"] == pytest.approx([(1-low)*0.2 + low*summary1, summary1])
    assert rows[sample_key(samples[1])]["target"] == pytest.approx([(1-low)*0.4 + low, 1.0])
    assert rows[sample_key(samples[2])]["target"] == [1.]
    first = samples[0]
    first_row = rows[sample_key(first)]
    dense = policy_advantages(first, first_row).dense(first)
    for (start, end, _), expected in zip(decision_spans(first), [first_row["target"][0]-0.1, summary1-0.2]):
        assert dense[start-1:end-1] == pytest.approx([expected] * (end-start))
    assert row == before


@pytest.mark.parametrize("case", ["no_compaction", "bad_summary", "empty_summary", "over_limit", "forced", "bad_first"])
def test_policy_and_critic_ownership(case):
    cfg = load_train_config(PRESET).training.value
    args = {
        "no_compaction": ([SEARCH, FINISH], dict(threshold=15000)),
        "bad_summary": ([SEARCH, "</think><summary>unfinished<|im_end|>"], {}),
        "empty_summary": ([SEARCH, "</think><summary></summary><|im_end|>"], {}),
        "over_limit": ([SEARCH, "</think><summary>" + "x" * 101 + "</summary><|im_end|>"], {}),
        "forced": ([SEARCH, FINISH], dict(max_compactions=0, force_answer_at_compaction_limit=True)),
        "bad_first": (["unfinished<|im_end|>"], {}),
    }
    outputs, kwargs = args[case]
    _, samples, chains = rollout(outputs, reward=0.9 if case == "forced" else 1., **kwargs)
    s, = samples
    spans = decision_spans(s)
    expected = {"no_compaction": "action", "forced": "forced_answer", "bad_first": "action"}.get(case, "summary")
    assert spans[-1][2] == expected
    old = {sample_key(s): [0.25]*len(spans)}
    row = hierarchical_rows(samples, chains, old, cfg)[sample_key(s)]
    assert row["target"][-1] == s.reward  # A failed summary can have a nonzero verifier score.
    if len(spans) == 2:
        assert row["target"][0] == pytest.approx(0.1 * 0.25 + 0.9 * s.reward)
    actor = policy_advantages(s, row)
    dense = actor.dense(s)
    assert all(v == 0 for v, keep in zip(dense, s.completion_mask) if not keep)
    for (start, end, _), advantage in zip(spans, row["advantage"], strict=True):
        eligible = case == "no_compaction" or start != spans[-1][0]
        assert dense[start-1:end-1] == [advantage if eligible else 0.0] * (end-start)
    if case == "bad_first":
        assert actor.values == () and len(row["value"]) == 1


@pytest.mark.parametrize("batch_transfers", [False, True])
def test_sparse_causal_heads_fit_freeze_resume_and_actor_batch(tiny, tmp_path, batch_transfers):
    src, _, _ = tiny
    cfg = HierarchicalValueConfig(enabled=True, architecture="separate", model_path=str(src),
                                  gae_lambda=0.6, num_bins=5, fitting_epochs=1, batch_decision_transfers=batch_transfers,
                                  prefix_microbatch_size=2, zero_initialize_head=False)
    critic = SeparateValueTrainer(src, src, cfg, dtype="float32", device="cpu",
                                 activation_checkpointing=False, advantage_estimator=METHOD)
    s = sample(rollout="q:0", turn="trajectory-1", reward=0.)
    s.trainable_kind = "malformed"
    s.generation_bounds = ((2, 3), (5, 7))
    s.generation_turn_ids = ("tool-1", "summary-1")
    s.malformed_completion_length = 2
    s.completion_mask = s.policy_mask(s.collection_assistant_token_mask[1:], cfg.reward_profile)
    samples = [s]
    chains = [[{"key": list(sample_key(s)), "reward": 0., "terminal": True}]]
    prep = critic._prepare_tokens(samples)
    with torch.no_grad():
        logits, = critic._token_logits(prep, [0])
        for i, (start, _, kind) in enumerate(decision_spans(s)):
            ids = torch.tensor([s.collection_full_token_ids[:start]])
            state = critic.model(input_ids=ids).last_hidden_state[0, -1]
            head = critic.head.summary_projection if kind == "summary" else critic.head.projection
            torch.testing.assert_close(logits[i], head(state))
    values, _ = critic.evaluate(samples)
    frozen = frozen_target_artifact(samples, values, "base", cfg, METHOD, chains, "source")
    original = deepcopy(critic.head.state_dict())
    targets = {sample_key(s): frozen["rows"][0]["target"]}
    # Both decisions belong to this rollout, including its policy-masked summary.
    labels = [int(y * (cfg.num_bins - 1) + 0.5) for y in targets[sample_key(s)]]
    expected_ce = -logits.float().log_softmax(-1)[range(len(labels)), labels].mean().item()
    _, metrics = critic.fit(samples, scalar_targets=targets)
    assert metrics["value/epoch_1/target_ce"] == pytest.approx(expected_ce)
    assert metrics["value/eval_after/summary/state_count"] == metrics["value/eval_after/research/state_count"] == 1
    assert all(not torch.equal(v, original[k]) for k, v in critic.head.state_dict().items())
    critic.frozen_digest, critic.source_critic_identity = frozen["digest"], "source"
    identity = critic.save(tmp_path / CRITIC_DIR, "next")
    resumed = SeparateValueTrainer(tmp_path / CRITIC_DIR, src, cfg, dtype="float32", device="cpu", resume=True,
                                  activation_checkpointing=False, advantage_estimator=METHOD)
    assert resumed.evaluate(samples) == critic.evaluate(samples)
    assert resumed.update_count == 1
    atomic_json(tmp_path / FROZEN_TARGETS, frozen)
    atomic_json(tmp_path / ADVANTAGES, {"version": 2, "critic_identity": identity, "frozen_digest": frozen["digest"],
                                       "rows": frozen["rows"]})
    advantages, _ = load_advantages(tmp_path / ADVANTAGES, samples, "base", cfg, estimator=METHOD,
                                    chains=chains, source_identity="source")
    actor = advantages[sample_key(s)]
    assert actor.positions == (1,)
    batch = build_verl_value_actor_dataproto(samples, advantages=[actor], value_weights=[0.], checkpoint_id="base", alignment=1)
    assert batch.batch["advantages"][0].tolist() == pytest.approx(actor.dense(s))
    assert json.loads((tmp_path / CRITIC_DIR / CRITIC_MANIFEST).read_text())["method"]["heads"] == ["research", "summary"]
    frozen["rows"][0]["target"][-1] = 0.75
    frozen["digest"] = digest({k: v for k, v in frozen.items() if k != "digest"})
    with pytest.raises(ValueError, match="returns disagree"):
        validate_frozen_targets(frozen, samples, "base", cfg, METHOD, chains=chains, source_identity="source")


def test_ledger_role_mismatch_rejected():
    _, samples, _ = rollout([SEARCH, SUMMARY, FINISH])
    s = samples[0]
    next(span for span in s.collection_token_spans if span["kind"] == "summary")["kind"] = "action"
    with pytest.raises(ValueError, match="ledger spans disagree"):
        decision_spans(s)


def test_lambda_defaults_and_validation():
    cfg = load_train_config(PRESET).training.value
    assert (cfg.gae_lambda, cfg.summary_gae_lambda) == (0.90, 1.00)
    for field in ("gae_lambda", "summary_gae_lambda"):
        with pytest.raises(ValueError):
            replace(cfg, **{field: float("nan")})


def test_zero_token_summary_uses_final_header_for_critic_only(tiny):
    path, _, _ = tiny
    cfg = HierarchicalValueConfig(enabled=True, architecture="separate", model_path=str(path))
    critic = SeparateValueTrainer(path, path, cfg, dtype="float32", device="cpu",
                                  activation_checkpointing=False, advantage_estimator=METHOD)
    s = sample(mask=[False, False, True, False, False, False, False])
    s.trainable_kind = "malformed"
    s.generation_bounds = ((2, 3), (7, 7))
    s.collection_token_spans = [
        dict(start=0, end=2, kind="action_header", sampled=False),
        dict(start=2, end=3, kind="action", sampled=True),
        dict(start=3, end=7, kind="summary_header", sampled=False),
    ]
    s.malformed_completion_length = 0
    assert len(critic.evaluate([s])[0][0]) == 2
    spans = decision_spans(s)
    assert policy_advantages(s, {"decisions": spans, "advantage": [0.1, 0.2]}).values == (0.1,)


def test_online_step_from_pretrained_heads_publishes_resumable_pair(tmp_path, monkeypatch):
    from value_pretraining_fixtures import make_batch
    from test_separate_value import patch_fsdp_driver
    from self_summarization_agent import critic_step, separate_value_trainer, train_step
    from self_summarization_agent.separate_value import validate_resume_checkpoint
    from self_summarization_agent.value_pretraining import fit_pretraining

    batch = make_batch(tmp_path, task_count=2, samples_per_task=2)
    cfg = batch.config
    value = HierarchicalValueConfig(enabled=True, architecture="separate", model_path=str(batch.actor),
                                    num_bins=5, fitting_epochs=1, rollout_minibatch_size=2,
                                    prefix_microbatch_size=2, activation_checkpointing=False)
    cfg.training = replace(cfg.training, advantage_estimator=METHOD, value=value,
                           value_pretraining=replace(cfg.training.value_pretraining, max_epochs=1))
    best = fit_pretraining(cfg, batch.actor, batch.path, tmp_path / "warmup", batch.allowed, device="cpu")
    cfg.training.value = replace(value, model_path=str(best))
    monkeypatch.setattr(separate_value_trainer, "SeparateValueTrainer",
                        lambda *args, **kwargs: SeparateValueTrainer(*args, **kwargs, device="cpu"))
    patch_fsdp_driver(monkeypatch)

    def run_critic(command, **kwargs):
        args = dict(zip(command[3::2], command[4::2], strict=True))
        critic_step.run(load_train_config(args["--config"]), args["--checkpoint"], args["--rollouts"],
                        args["--output"], args["--output-id"])

    monkeypatch.setattr(train_step.subprocess, "run", run_critic)
    out = tmp_path / "iteration-00001"
    train_step.run_train_step(cfg, checkpoint_path=batch.actor, rollout_path=batch.path, output_checkpoint_path=out)
    assert validate_resume_checkpoint(out)
    artifact = json.loads((out / ADVANTAGES).read_text())
    assert artifact["metrics"]["value/prefit/summary/state_count"] == 2
    assert artifact["metrics"]["value/eval_after/research/state_count"] == 6
