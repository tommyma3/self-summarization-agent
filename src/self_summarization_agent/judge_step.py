from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
from typing import Any

from self_summarization_agent.jsonl_io import load_rollout_rows as _load_rollout_rows
from self_summarization_agent.checkpoints import checkpoint_id_from_path
from self_summarization_agent.config import load_train_config, parse_cli_overrides
from self_summarization_agent.dataset import QueryExample, load_query_examples, split_train_eval_examples
from self_summarization_agent.generation import build_generator
from self_summarization_agent.judge import JudgeDecision, RewardJudge
from self_summarization_agent.launcher_utils import append_jsonl, ensure_dir
from self_summarization_agent.rewards import (
    BINARY_REWARD,
    apply_terminal_reward,
    assign_runtime_rewards,
    has_runtime_reward,
    trainable_turn_ids_from_records,
)
from self_summarization_agent.trajectory import extract_trainable_samples


def _load_examples_by_query_id(config, *, split: str) -> dict[str, QueryExample]:
    examples = load_query_examples(
        config.experiment.bc_plus_root,
        config.dataset,
        require_answers=True,
        seed=config.experiment.seed,
    )
    train_examples, eval_examples = split_train_eval_examples(
        examples,
        train_limit=config.dataset.train_limit,
        eval_limit=config.dataset.eval_limit,
    )
    if split == "train":
        selected_examples = train_examples
    elif split == "eval":
        selected_examples = eval_examples
    else:
        raise ValueError(f"Unsupported judge split: {split}")
    return {example.query_id: example for example in selected_examples}


def build_judge(config) -> RewardJudge:
    if not config.judge.enabled:
        raise ValueError("judge.enabled must be true for judge_step")
    if config.judge.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in config.judge.gpu_ids)
    judge_model_config = replace(
        config.model,
        backend=config.judge.backend or config.model.backend,
        model_path=config.judge.model_path or config.model.judge_model_path or config.model.model_path,
        judge_model_path=None,
        tensor_parallel_size=config.judge.tensor_parallel_size
        if config.judge.tensor_parallel_size is not None
        else config.model.tensor_parallel_size,
        attention_backend=config.judge.attention_backend
        if config.judge.attention_backend is not None
        else config.model.attention_backend,
        max_model_len=config.judge.max_model_len
        if config.judge.max_model_len is not None
        else config.model.max_model_len,
        gpu_memory_utilization=config.judge.gpu_memory_utilization
        if config.judge.gpu_memory_utilization is not None
        else config.model.gpu_memory_utilization,
    )
    return RewardJudge(build_generator(judge_model_config, judge_config=config.judge))


def _validate_raw_row(row: dict[str, Any], *, index: int, expected_checkpoint_id: str | None) -> None:
    if expected_checkpoint_id is not None and row.get("policy_checkpoint_id") != expected_checkpoint_id:
        raise ValueError(
            f"Rollout row {index} checkpoint mismatch: expected {expected_checkpoint_id!r}, "
            f"got {row.get('policy_checkpoint_id')!r}"
        )
    if "turn_rewards" in row:
        raise ValueError(f"Rollout row {index} is already judged; expected raw rollout rows")
    if not isinstance(row.get("query_id"), str):
        raise ValueError(f"Rollout row {index} is missing query_id")
    if not isinstance(row.get("turn_records"), list):
        raise ValueError(f"Rollout row {index} is missing turn_records")
    if not isinstance(row.get("trajectory_records"), list):
        raise ValueError(
            f"Rollout row {index} is missing trajectory_records; recollect this rollout with the interval schema"
        )
    if not isinstance(row.get("summary_turns"), list):
        raise ValueError(f"Rollout row {index} is missing summary_turns")


def apply_decision_to_rollout_row(
    row: dict[str, Any], decision: JudgeDecision, *, reward_profile: str = BINARY_REWARD,
) -> dict[str, Any]:
    status = row.get("status")
    judged_row = dict(row, reward_profile=reward_profile)
    trajectory_records = row["trajectory_records"]
    trainable_turn_ids = trainable_turn_ids_from_records(trajectory_records)
    rollout_id = f"{row.get('query_id')}:{row.get('rollout_index')}"
    turn_rewards = assign_runtime_rewards(status, trainable_turn_ids)
    if turn_rewards is not None:
        judged_row["turn_rewards"] = turn_rewards
        judged_row["trainable_sample_count"] = len(
            extract_trainable_samples(trajectory_records, turn_rewards, rollout_id=rollout_id, reward_profile=reward_profile)
        )
        judged_row["judge"] = {
            "outcome": status,
            "judge_prompt": None,
            "judge_response": None,
            "parse_error": False,
            "rollout_index": row.get("rollout_index"),
        }
        return judged_row

    turn_rewards = apply_terminal_reward(
        outcome=decision.outcome,
        reward_profile=reward_profile,
        forced_answer_reasons=row.get("token_usage", {}).get("forced_answer_reasons", ()),
        trainable_turn_ids=trainable_turn_ids,
    )
    judged_row["turn_rewards"] = turn_rewards
    judged_row["trainable_sample_count"] = len(
        extract_trainable_samples(trajectory_records, turn_rewards, rollout_id=rollout_id, reward_profile=reward_profile)
    )
    judged_row["judge"] = {
        "outcome": decision.outcome,
        "judge_prompt": decision.judge_prompt,
        "judge_response": decision.judge_response,
        "parse_error": decision.parse_error,
        "rollout_index": row.get("rollout_index"),
    }
    return judged_row


def _apply_swe_smith_verification(row, examples):
    # Malformed turns retain their status for policy masking. Test success
    # still rewards earlier actions and intervals in the same rollout.
    verification = row.get("verification")
    task_id = row["query_id"]
    if (not isinstance(verification, dict) or verification.get("benchmark") != "swe_smith"
            or verification.get("instance_id") != task_id or type(verification.get("resolved")) is not bool
            or task_id not in examples or examples[task_id].query != row.get("query")):
        raise ValueError(f"Missing or mismatched SWE-Smith verification for {task_id}")
    records = row["trajectory_records"]
    outcome = "correct_answer" if verification["resolved"] else "wrong_answer"
    rewards = apply_terminal_reward(outcome, trainable_turn_ids=trainable_turn_ids_from_records(records))
    samples = extract_trainable_samples(records, rewards, rollout_id=f"{task_id}:{row['rollout_index']}")
    return dict(row, reward_profile=BINARY_REWARD, turn_rewards=rewards, trainable_sample_count=len(samples),
                judge=dict(outcome=outcome, judge_prompt=None, judge_response=None,
                           parse_error=False, rollout_index=row["rollout_index"]))


def judge_rollout_rows(
    rows: list[dict[str, Any]],
    *,
    judge: RewardJudge | None,
    examples_by_query_id: dict[str, QueryExample],
    expected_checkpoint_id: str | None = None,
    reward_profile=BINARY_REWARD,
) -> list[dict[str, Any]]:
    for index, row in enumerate(rows, start=1):
        _validate_raw_row(row, index=index, expected_checkpoint_id=expected_checkpoint_id)

    if judge is None:
        return [_apply_swe_smith_verification(row, examples_by_query_id) for row in rows]

    judge_items: list[tuple[QueryExample, str, str]] = []
    judge_row_indices: list[int] = []
    decisions_by_row_index: dict[int, JudgeDecision] = {}
    for index, row in enumerate(rows):
        if has_runtime_reward(row.get("status")):
            decisions_by_row_index[index] = JudgeDecision(
                outcome="wrong_answer",
                judge_prompt=None,
                judge_response=None,
                parse_error=False,
            )
            continue
        query_id = row["query_id"]
        example = examples_by_query_id.get(query_id)
        if example is None:
            raise ValueError(f"Rollout row {index + 1} references unknown query_id: {query_id}")
        judge_items.append((example, str(row.get("status") or ""), str(row.get("final_answer") or "")))
        judge_row_indices.append(index)

    judge_decisions = judge.evaluate_batch(judge_items)
    if len(judge_decisions) != len(judge_items):
        raise ValueError(f"Judge returned {len(judge_decisions)} decisions for {len(judge_items)} rows")
    for row_index, decision in zip(judge_row_indices, judge_decisions):
        decisions_by_row_index[row_index] = decision

    return [
        apply_decision_to_rollout_row(row, decisions_by_row_index[index], reward_profile=reward_profile)
        for index, row in enumerate(rows)
    ]


def judge_rollouts(
    config,
    *,
    rollout_path: str | Path,
    output_path: str | Path,
    checkpoint_path: str | Path | None = None,
    judge: RewardJudge | None = None,
    examples_by_query_id: dict[str, QueryExample] | None = None,
    split: str = "train",
) -> Path:
    expected_checkpoint_id = checkpoint_id_from_path(checkpoint_path) if checkpoint_path is not None else None
    rows = _load_rollout_rows(rollout_path)
    examples = examples_by_query_id or _load_examples_by_query_id(config, split=split)

    judge = None if config.benchmark.name == "swe_smith" else judge or build_judge(config)
    judged_rows = judge_rollout_rows(
        rows,
        judge=judge,
        reward_profile=config.benchmark.reward_profile,
        examples_by_query_id=examples,
        expected_checkpoint_id=expected_checkpoint_id,
    )

    output = Path(output_path)
    ensure_dir(output.parent)
    if output.exists():
        output.unlink()
    for row in judged_rows:
        append_jsonl(output, row)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge raw rollout artifacts and assign trainable rewards.")
    parser.add_argument("--config", required=True, help="Path to the train YAML config.")
    parser.add_argument("--rollouts", required=True, help="Raw rollout JSONL path.")
    parser.add_argument("--output", required=True, help="Judged rollout JSONL output path.")
    parser.add_argument("--checkpoint", default=None, help="Optional policy checkpoint path for row validation.")
    parser.add_argument("--split", choices=["train", "eval"], default="train", help="Dataset split used by the rollouts.")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config, parse_cli_overrides(args.overrides))
    output = judge_rollouts(
        config,
        rollout_path=args.rollouts,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        split=args.split,
    )
    print(output)


if __name__ == "__main__":
    main()
