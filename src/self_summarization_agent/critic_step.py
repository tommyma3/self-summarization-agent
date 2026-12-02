"""Process-isolated critic fitting; exits before the policy trainer allocates GPUs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import time

from self_summarization_agent.config import load_train_config
from self_summarization_agent.rewards import BINARY_REWARD, skip_rollout_samples, validate_reward_profile
from self_summarization_agent.separate_value import (
    ADVANTAGES, CRITIC_DIR, atomic_json, digest, sample_fingerprint, sample_key,
    validate_resume_checkpoint, validate_samples, FROZEN_TARGETS, frozen_target_artifact,
    validate_frozen_targets, source_critic_identity,
)
from self_summarization_agent.segment_returns import ordered_rollout_chains

EVALSET_PREFIX = "value/evalset"
TIMINGS_FILE = "critic_phase_timings.json"


def scheduled_iteration(interval, checkpoint_id):
    """Use the output iteration, never the number of critic optimizer steps."""
    if interval == 1:
        return True
    match = re.fullmatch(r"iteration-(\d+)", checkpoint_id.removeprefix(".").removesuffix(".incomplete"))
    return bool(interval and match and int(match[1]) > 0 and int(match[1]) % interval == 0)


def evaluate_on_eval_collection(critic, rollouts_path, checkpoint_name):
    """Score the freshly fitted critic on its own policy's evaluation states.

    A value network corresponds to the behavior checkpoint it was fit against;
    ``iteration-<name>.eval.jsonl`` holds checkpoint-evaluation rollouts generated
    by that same policy. The critic consumes exact state IDs and rewards.
    """
    from self_summarization_agent.train_step import _load_rollout_rows
    from self_summarization_agent.trajectory import _extract_collection_tokens, extract_trainable_samples
    from self_summarization_agent.value_diagnostics import value_diagnostics

    started = time.monotonic()
    eval_path = Path(rollouts_path).parent / f"{checkpoint_name}.eval.jsonl"
    tags = {f"{EVALSET_PREFIX}/policy_id": checkpoint_name,
            f"{EVALSET_PREFIX}/data_policy_id": checkpoint_name,
            f"{EVALSET_PREFIX}/rollout_path": str(eval_path.resolve())}
    if not eval_path.is_file():
        return {f"{EVALSET_PREFIX}_skipped": "missing_eval_rollouts", **tags}
    rows = [row for row in _load_rollout_rows(eval_path)
            if row.get("policy_checkpoint_id") == checkpoint_name]
    if not rows:
        return {f"{EVALSET_PREFIX}_skipped": "no_rows_for_policy", **tags}
    native_cache_fail_count = 0
    eval_samples = []
    profile = getattr(getattr(critic, "config", None), "reward_profile", BINARY_REWARD)
    for row in rows:
        validate_reward_profile(row, profile)
        if skip_rollout_samples(row):
            continue
        records = []
        rewards = dict(row["turn_rewards"])
        for record in row["trajectory_records"]:
            turn_id = record["turn_id"]
            try:
                ids, _, _ = _extract_collection_tokens(record, turn_id=turn_id)
            except ValueError:
                ids = None
            if ids is None:
                native_cache_fail_count += 1
                rewards.pop(turn_id, None)
                continue
            records.append({**record, "training_cache": None})
        row_samples = extract_trainable_samples(
            records, rewards, rollout_id=f"{row['query_id']}:{row['rollout_index']}", reward_profile=profile,
        )
        for sample in row_samples:
            sample.input_ids = sample.collection_full_token_ids[:-1]
            sample.labels = sample.collection_full_token_ids[1:]
            sample.mark_malformed_completion(row["trajectory_records"][-1], row.get("status"))
            sample.completion_mask = sample.policy_mask(sample.collection_assistant_token_mask[1:], profile)
        eval_samples.extend(row_samples)
    if not eval_samples:
        return {f"{EVALSET_PREFIX}_skipped": "no_eval_states",
                f"{EVALSET_PREFIX}/native_cache_fail_count": native_cache_fail_count, **tags}
    prepare_seconds = time.monotonic() - started
    started = time.monotonic()
    values, losses = critic.evaluate(eval_samples, require_reference_logprobs=False)
    inference_seconds = time.monotonic() - started
    started = time.monotonic()
    metrics = value_diagnostics(eval_samples, values, losses, prefix=EVALSET_PREFIX, reward_profile=profile,
                                granularity=getattr(critic, "method", {}).get("granularity"))
    metrics.update({f"{EVALSET_PREFIX}/eval_scope": "same_policy_eval_collection",
                    f"{EVALSET_PREFIX}/prepare_seconds": prepare_seconds,
                    f"{EVALSET_PREFIX}/inference_seconds": inference_seconds,
                    f"{EVALSET_PREFIX}/diagnostics_seconds": time.monotonic() - started,
                    f"{EVALSET_PREFIX}/native_cache_fail_count": native_cache_fail_count, **tags})
    return metrics


def run(config, checkpoint, rollouts, output, output_id, progress=None):
    total_started = time.monotonic()
    # Imported only after the parent has configured this subprocess's GPU visibility.
    from self_summarization_agent.train_step import _load_rollout_rows, samples_from_rollout_rows
    from self_summarization_agent.separate_value_trainer import SeparateValueTrainer
    from self_summarization_agent.trainer import _write_training_progress
    checkpoint, output = Path(checkpoint), Path(output)
    started = time.monotonic()
    rollout_rows = _load_rollout_rows(rollouts)
    if config.benchmark.name == "swe-dev":
        from .benchmarks.swe_dev.selection import select_training_rows
        rollout_rows, selection_report = select_training_rows(rollout_rows, config)
        if not selection_report["selected_groups"]:
            raise ValueError("No complete eligible SWE task groups; no critic update")
    samples = samples_from_rollout_rows(rollout_rows, expected_checkpoint_id=checkpoint.name, reward_profile=config.training.value.reward_profile,
                                       retain_critic_only_states=True)
    validate_samples(samples, config.training.max_sequence_length, config.training.value.reward_profile)
    estimator = config.training.advantage_estimator
    chains = ordered_rollout_chains(rollout_rows, samples, config.training.value.reward_profile) if estimator in {"compaction_gae_value", "token_mc_value", "hierarchical_gae_value"} else []
    resume = validate_resume_checkpoint(checkpoint)
    source = checkpoint / CRITIC_DIR if resume else config.training.value.model_path
    phases = {"value/sample_load_seconds": time.monotonic() - started}
    _write_training_progress(progress, "critic_load", source=str(source))
    started = time.monotonic()
    critic = SeparateValueTrainer(source, checkpoint, config.training.value, dtype=config.model.dtype,
        resume=resume, activation_checkpointing=config.training.activation_checkpointing, progress_path=progress,
        advantage_estimator=estimator)
    synchronize = getattr(critic, "synchronize", lambda: None)
    synchronize()
    phases["value/model_load_seconds"] = time.monotonic() - started
    critic.detailed_diagnostics = scheduled_iteration(config.training.value.diagnostics_interval, output_id)
    if estimator == "token_mc_value":
        from .token_value_artifacts import run_token_critic
        return run_token_critic(config, checkpoint, output, output_id, samples, source, resume, critic, rollouts, phases)
    frozen = None
    prefit_metrics = {}
    timing = config.training.value.baseline_timing
    if timing in {"pre_fit", "pre_final_epoch"}:
        source_identity = source_critic_identity(source, resume=resume)
        frozen_path = output / FROZEN_TARGETS
    if timing == "pre_final_epoch":
        # A retry refits from the committed source. Capture that attempt's
        # intermediate predictions together with its newly fitted critic.
        values, metrics, baseline = critic.fit_with_epoch_baselines(
            samples, chains, max_sequence_length=config.training.max_sequence_length)
        started = time.monotonic()
        frozen = frozen_target_artifact(samples, baseline, checkpoint.name, config.training.value,
                                        estimator, chains, source_identity)
        atomic_json(frozen_path, frozen)
        phases["value/frozen_target_seconds"] = time.monotonic() - started
    elif timing == "pre_fit":
        from self_summarization_agent.value_diagnostics import value_diagnostics
        started = time.monotonic()
        if frozen_path.exists():
            frozen = json.loads(frozen_path.read_text())
            validate_frozen_targets(frozen, samples, checkpoint.name, config.training.value, estimator,
                                    chains=chains, source_identity=source_identity)
        else:
            _write_training_progress(progress, "critic_prefit_predictions", state_count=len(samples))
            old_values, old_losses = critic.evaluate(samples)
            if samples:
                prefit_metrics = value_diagnostics(samples, old_values, old_losses, prefix="value/prefit",
                                                   detailed=critic.detailed_diagnostics, reward_profile=config.training.value.reward_profile,
                                                   granularity=getattr(critic, "method", {}).get("granularity"))
            frozen = frozen_target_artifact(samples, old_values, checkpoint.name, config.training.value,
                                            estimator, chains, source_identity)
            atomic_json(frozen_path, frozen)
        phases["value/frozen_target_seconds"] = time.monotonic() - started
        targets = {tuple(row["key"]): row["target"] for row in frozen["rows"]}
        values, metrics = critic.fit(samples, max_sequence_length=config.training.max_sequence_length,
                                     scalar_targets=targets)
        metrics.update(prefit_metrics)
    else:
        values, metrics = critic.fit(samples, max_sequence_length=config.training.max_sequence_length)
    if frozen is not None:
        critic.frozen_digest = frozen["digest"]
        critic.source_critic_identity = source_identity
    _write_training_progress(progress, "critic_save")
    started = time.monotonic()
    identity = critic.save(output / CRITIC_DIR, output_id)
    synchronize()
    phases["value/checkpoint_save_seconds"] = time.monotonic() - started
    started = time.monotonic()
    if scheduled_iteration(config.training.value.evalset_interval, output_id):
        _write_training_progress(progress, "critic_evalset", policy_id=checkpoint.name)
        metrics.update(evaluate_on_eval_collection(critic, rollouts, checkpoint.name))
    else:
        metrics[f"{EVALSET_PREFIX}_skipped"] = (
            "disabled" if config.training.value.evalset_interval == 0 else "not_scheduled")
    phases["value/evalset_seconds"] = time.monotonic() - started
    started = time.monotonic()
    advantages = ([row["advantage"] for row in frozen["rows"]] if frozen is not None else
                  [s.reward - v for s, v in zip(samples, values)])
    if estimator == "hierarchical_gae_value":
        advantages = [a for interval in advantages for a in interval]
    if advantages:
        mean_advantage = sum(advantages) / len(advantages)
        metrics.update({"value/advantage_mean": mean_advantage,
            "value/advantage_std": (sum((a - mean_advantage) ** 2 for a in advantages) / len(advantages)) ** 0.5,
            "value/advantage_min": min(advantages), "value/advantage_max": max(advantages)})
    metrics["value/advantage_near_zero_fraction"] = sum(abs(a) < 1e-6 for a in advantages) / max(1, len(advantages))
    if frozen is not None:
        body = {"version": 2, "critic_identity": identity, "frozen_digest": frozen["digest"],
                "rows": frozen["rows"], "metrics": metrics}
        if estimator != "hierarchical_gae_value":
            from self_summarization_agent.value_diagnostics import frozen_target_diagnostics
            metrics.update(frozen_target_diagnostics(samples, frozen["rows"], chains,
                                                    config.training.value.num_bins, config.training.value.reward_profile))
    else:
        body = {"version": 1, "behavior_checkpoint_id": checkpoint.name,
            "critic_identity": identity, "sample_fingerprint": sample_fingerprint(samples),
            "config_fingerprint": digest(asdict(config.training.value)),
            "rows": [{"key": sample_key(s), "value": v, "advantage": a}
                     for s, v, a in zip(samples, values, advantages)], "metrics": metrics}
    phases["value/advantage_prepare_seconds"] = time.monotonic() - started
    metrics.update(phases)
    started = time.monotonic()
    atomic_json(output / ADVANTAGES, body)
    phases["value/advantage_export_seconds"] = time.monotonic() - started
    phases["value/critic_total_seconds"] = time.monotonic() - total_started
    # A small sidecar measures the actual artifact write without rewriting it to time itself.
    atomic_json(output / TIMINGS_FILE, phases)
    _write_training_progress(progress, "advantages_ready", state_count=len(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "rollouts", "output", "output-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--progress")
    args = parser.parse_args()
    run(load_train_config(args.config), args.checkpoint, args.rollouts, args.output, args.output_id, args.progress)


if __name__ == "__main__":
    main()
