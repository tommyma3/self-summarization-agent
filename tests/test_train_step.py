from self_summarization_agent.trajectory import TOKEN_CACHE_VERSION

import json
from dataclasses import dataclass, replace
from pathlib import Path

from self_summarization_agent.config import (
    DatasetConfig,
    ExperimentConfig,
    JudgeConfig,
    ModelConfig,
    RetrievalConfig,
    RolloutConfig,
    RuntimeConfig,
    TrainConfig,
    TrainingConfig,
)
from self_summarization_agent.train_step import run_train_step
from self_summarization_agent.trainer import _prepare_policy_batch


@dataclass(slots=True)
class FakeUpdateMetrics:
    sample_count: int
    mean_reward: float
    mean_advantage: float
    loss: float
    extra_metrics: dict | None = None


class FakeTrainer:
    def __init__(self) -> None:
        self.grouped_samples = None
        self.saved_checkpoints: list[str] = []

    def step(self, grouped_samples):
        self.grouped_samples = grouped_samples
        flat = [sample for samples in grouped_samples.values() for sample in samples]
        return FakeUpdateMetrics(
            sample_count=len(flat),
            mean_reward=sum(sample.reward for sample in flat) / len(flat) if flat else 0.0,
            mean_advantage=0.0,
            loss=0.0,
        )

    def save_checkpoint(self, path: str) -> None:
        checkpoint = Path(path)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "model.safetensors").write_text("weights", encoding="utf-8")
        self.saved_checkpoints.append(path)


def training_cache(reference_logprob: float = -0.5) -> dict:
    return {
        "version": TOKEN_CACHE_VERSION,
        "input_ids": [1, 2],
        "labels": [2, 3],
        "completion_mask": [False, True],
        "reference_logprob": reference_logprob,
        "reference_logprobs": [0.0, reference_logprob],
        "reference_logprob_source": "policy_rescore",
        "state_prefix_length": 1,
    }


def trajectory_record(record_id: str, *, termination_kind: str, cache: bool = True) -> dict:
    record = {
        "schema_version": 3,
        "query_id": "q1",
        "turn_id": record_id,
        "kind": "trajectory",
        "termination_kind": termination_kind,
        "messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "task state"},
            {"role": "assistant", "content": "reasoning and completion"},
        ],
    }
    if cache:
        record["training_cache"] = training_cache(-0.5)
    return record


def train_config(tmp_path: Path) -> TrainConfig:
    return TrainConfig(
        experiment=ExperimentConfig(name="demo", seed=1, output_root=str(tmp_path), bc_plus_root=str(tmp_path)),
        dataset=DatasetConfig(limit=1),
        retrieval=RetrievalConfig(backend="faiss", index_path="unused"),
        model=ModelConfig(model_path="unused"),
        rollout=RolloutConfig(backend="vllm_offline"),
        runtime=RuntimeConfig(context_threshold_tokens=1000, max_context_tokens=1024, tool_budget=4),
        judge=JudgeConfig(enabled=True),
        training=TrainingConfig(group_size=2),
    )


def write_rollout(path: Path, checkpoint_id: str, *, summary_tokens: int | None = None) -> None:
    turn_records = [
        {
            "query_id": "q1",
            "turn_id": "tool-1",
            "kind": "tool",
            "prompt": "tool prompt",
            "completion": '{"tool_name": "search", "arguments": {"query": "question"}}',
        },
        {
            "query_id": "q1",
            "turn_id": "final-answer",
            "kind": "final_answer",
            "prompt": "prompt",
            "completion": '{"tool_name": "finish", "arguments": {"answer": "done"}}',
        },
    ]
    trajectory_records = [trajectory_record("trajectory-1", termination_kind="final_answer")]
    if summary_tokens is not None:
        turn_records.insert(
            0,
            {
                "query_id": "q1",
                "turn_id": "summary-1",
                "kind": "summary",
                "prompt": "summary prompt",
                "completion": "<think>internal reasoning</think>\nsummary body",
                "summary_tokens": summary_tokens,
            },
        )
        trajectory_records = [
            trajectory_record("trajectory-1", termination_kind="compaction"),
            trajectory_record("trajectory-2", termination_kind="final_answer"),
        ]
    turn_rewards = {record["turn_id"]: 1.0 for record in trajectory_records}
    row = {
        "policy_checkpoint_id": checkpoint_id,
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": len(trajectory_records),
        "turn_records": turn_records,
        "trajectory_records": trajectory_records,
        "turn_rewards": turn_rewards,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def write_malformed_rollout(path: Path, checkpoint_id: str) -> None:
    row = {
        "policy_checkpoint_id": checkpoint_id,
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": 2,
        "status": "malformed_tool_call",
        "turn_records": [
            {
                "query_id": "q1",
                "turn_id": "summary-1",
                "kind": "summary",
                "prompt": "prompt",
                "completion": "summary",
            },
            {
                "query_id": "q1",
                "kind": "tool",
                "turn_id": "tool-2",
                "prompt": "tool prompt",
                "completion": '{"tool_name": "search"}',
            },
        ],
        "trajectory_records": [
            trajectory_record("trajectory-1", termination_kind="compaction"),
            trajectory_record("trajectory-2", termination_kind="malformed"),
        ],
        "turn_rewards": {"trajectory-1": -1.0, "trajectory-2": -1.0},
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def write_raw_rollout(path: Path, checkpoint_id: str) -> None:
    row = {
        "policy_checkpoint_id": checkpoint_id,
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": None,
        "turn_records": [
            {
                "query_id": "q1",
                "turn_id": "final-answer",
                "kind": "final_answer",
                "prompt": "prompt",
                "completion": '{"tool_name": "finish", "arguments": {"answer": "done"}}',
            }
        ],
        "trajectory_records": [trajectory_record("trajectory-1", termination_kind="final_answer", cache=False)],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def write_uncached_judged_rollout(path: Path, checkpoint_id: str) -> None:
    row = {
        "policy_checkpoint_id": checkpoint_id,
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": 1,
        "turn_records": [
            {
                "query_id": "q1",
                "turn_id": "final-answer",
                "kind": "final_answer",
                "prompt": "prompt",
                "completion": '{"tool_name": "finish", "arguments": {"answer": "done"}}',
            }
        ],
        "trajectory_records": [trajectory_record("trajectory-1", termination_kind="final_answer", cache=False)],
        "turn_rewards": {"trajectory-1": 1.0},
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_run_train_step_consumes_matching_rollouts_and_saves_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_rollout(rollout_path, "step-00001")
    output_checkpoint = tmp_path / "checkpoints" / "step-00002"
    trainer = FakeTrainer()

    run_train_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=rollout_path,
        output_checkpoint_path=output_checkpoint,
        trainer=trainer,
    )

    assert trainer.grouped_samples is not None
    assert list(trainer.grouped_samples) == ["q1"]
    assert trainer.saved_checkpoints == [str(output_checkpoint)]
    assert (output_checkpoint / ".complete").exists()


def test_run_train_step_writes_backend_and_extra_metrics(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_rollout(rollout_path, "step-00001", summary_tokens=3)
    output_checkpoint = tmp_path / "checkpoints" / "step-00002"
    metrics_path = tmp_path / "step_metrics.jsonl"

    class MetricsTrainer(FakeTrainer):
        def step(self, grouped_samples):
            metrics = super().step(grouped_samples)
            metrics.extra_metrics = {"backend": "verl_ray", "verl_ray/sample_count": metrics.sample_count}
            return metrics

    config = train_config(tmp_path)
    config.training.backend = "verl_ray"

    run_train_step(
        config,
        checkpoint_path=checkpoint,
        rollout_path=rollout_path,
        output_checkpoint_path=output_checkpoint,
        output_checkpoint_id="iteration-00002",
        metrics_path=metrics_path,
        trainer=MetricsTrainer(),
    )

    metric_row = json.loads(metrics_path.read_text(encoding="utf-8").strip())
    assert metric_row["training_backend"] == "verl_ray"
    assert metric_row["next_checkpoint_id"] == "iteration-00002"
    assert metric_row["backend"] == "verl_ray"
    assert metric_row["verl_ray/sample_count"] == 2
    assert metric_row["avg_summary_tokens"] == 3


def test_run_train_step_rejects_checkpoint_mismatch_before_trainer_mutation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_rollout(rollout_path, "other-step")
    trainer = FakeTrainer()

    try:
        run_train_step(
            train_config(tmp_path),
            checkpoint_path=checkpoint,
            rollout_path=rollout_path,
            output_checkpoint_path=tmp_path / "next",
            trainer=trainer,
        )
    except ValueError as exc:
        assert "checkpoint mismatch" in str(exc)
    else:
        raise AssertionError("Expected checkpoint mismatch to fail")

    assert trainer.grouped_samples is None
    assert trainer.saved_checkpoints == []


def test_grpo_keeps_malformed_rollout_reward_and_masks_only_the_failed_generation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_malformed_rollout(rollout_path, "step-00001")
    output_checkpoint = tmp_path / "checkpoints" / "step-00002"
    trainer = FakeTrainer()

    run_train_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=rollout_path,
        output_checkpoint_path=output_checkpoint,
        trainer=trainer,
    )

    assert trainer.grouped_samples is not None
    assert [sample.turn_id for sample in trainer.grouped_samples["q1"]] == ["trajectory-1", "trajectory-2"]
    assert [sample.reward for sample in trainer.grouped_samples["q1"]] == [0.0, 0.0]
    assert [s.completion_mask for s in trainer.grouped_samples["q1"]] == [[False, True], [False, False]]
    failed = trainer.grouped_samples["q1"]
    success = replace(failed[0], rollout_id="q1:1", reward=1., completion_mask=[False, True])
    batch = _prepare_policy_batch({"q1": [*failed, success]}, include_zero_advantage=True)
    assert [sample for sample, _ in batch.contributing] == [failed[0], success]
    assert batch.contributing[0][1] < 0 < batch.contributing[1][1]
    assert trainer.saved_checkpoints == [str(output_checkpoint)]


def test_run_train_step_rejects_raw_unjudged_rollouts(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_raw_rollout(rollout_path, "step-00001")
    trainer = FakeTrainer()

    try:
        run_train_step(
            train_config(tmp_path),
            checkpoint_path=checkpoint,
            rollout_path=rollout_path,
            output_checkpoint_path=tmp_path / "step-00002",
            trainer=trainer,
        )
    except ValueError as exc:
        assert "turn_records, trajectory_records, or turn_rewards" in str(exc)
    else:
        raise AssertionError("Expected raw rollout rows to be rejected")

    assert trainer.grouped_samples is None


def test_run_train_step_rejects_uncached_judged_rollouts(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    write_uncached_judged_rollout(rollout_path, "step-00001")
    trainer = FakeTrainer()

    try:
        run_train_step(
            train_config(tmp_path),
            checkpoint_path=checkpoint,
            rollout_path=rollout_path,
            output_checkpoint_path=tmp_path / "step-00002",
            trainer=trainer,
        )
    except ValueError as exc:
        assert "uncached trainable samples" in str(exc)
    else:
        raise AssertionError("Expected uncached judged rollout rows to be rejected")

    assert trainer.grouped_samples is None


def summary_only_record(record_id: str) -> dict:
    record = trajectory_record(record_id, termination_kind="compaction", cache=False)
    record["turn_ids"] = ["summary-1"]
    record["collection_tokens"] = {
        "version": 2,
        "full_token_ids": [10, 11, 21],
        "assistant_token_mask": [False, False, True],
        "generations": [
            {
                "prompt_token_ids": [10, 11],
                "completion_token_ids": [21],
                "full_token_ids": [10, 11, 21],
                "completion_token_logprobs": [-0.3],
                "logprobs_mode": "full_vocab_raw_logprobs",
            },
        ],
    }
    return record


def test_run_train_step_skips_summary_only_records_under_tool_calls_only(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    trainable_record = trajectory_record("trajectory-1", termination_kind="final_answer")
    trainable_record["training_cache"] = {
        **training_cache(-0.5),
        "loss_mask_policy": "tool_calls_only",
    }
    trajectory_records = [trainable_record, summary_only_record("trajectory-2")]
    row = {
        "policy_checkpoint_id": "step-00001",
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": len(trajectory_records),
        "turn_records": [
            {
                "query_id": "q1",
                "turn_id": "final-answer",
                "kind": "final_answer",
                "prompt": "prompt",
                "completion": "completion",
            }
        ],
        "trajectory_records": trajectory_records,
        "turn_rewards": {record["turn_id"]: 1.0 for record in trajectory_records},
    }
    rollout_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output_checkpoint = tmp_path / "checkpoints" / "step-00002"
    trainer = FakeTrainer()
    config = train_config(tmp_path)
    config.training.train_compaction_tokens = False

    run_train_step(
        config,
        checkpoint_path=checkpoint,
        rollout_path=rollout_path,
        output_checkpoint_path=output_checkpoint,
        trainer=trainer,
    )

    assert [sample.turn_id for sample in trainer.grouped_samples["q1"]] == ["trajectory-1"]
    assert trainer.saved_checkpoints == [str(output_checkpoint)]


def test_run_train_step_all_excluded_rows_produce_empty_update(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    rollout_path = tmp_path / "rollouts.jsonl"
    row = {
        "policy_checkpoint_id": "step-00001",
        "query_id": "q1",
        "rollout_index": 0,
        "trainable_sample_count": 1,
        "turn_records": [],
        "trajectory_records": [summary_only_record("trajectory-1")],
        "turn_rewards": {"trajectory-1": 1.0},
    }
    rollout_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output_checkpoint = tmp_path / "checkpoints" / "step-00002"
    trainer = FakeTrainer()
    config = train_config(tmp_path)
    config.training.train_compaction_tokens = False

    run_train_step(
        config,
        checkpoint_path=checkpoint,
        rollout_path=rollout_path,
        output_checkpoint_path=output_checkpoint,
        trainer=trainer,
    )

    assert trainer.grouped_samples == {}
    assert trainer.saved_checkpoints == [str(output_checkpoint)]
