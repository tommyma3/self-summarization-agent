import json
from pathlib import Path

from self_summarization_agent.cache_step import (
    _attach_training_caches,
    _row_has_current_training_cache,
    _validate_cached_row,
    build_cache_scorer,
    run_cache_step,
)
from self_summarization_agent.trajectory import is_training_cache_current, TOKEN_CACHE_VERSION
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


class FakeScorer:
    def __init__(self) -> None:
        self.seen_batches: list[list[str]] = []

    def cache_samples(self, samples):
        self.seen_batches.append([sample.turn_id for sample in samples])
        return [
            {
                "version": TOKEN_CACHE_VERSION,
                "input_ids": [1, index + 2],
                "labels": [index + 2, index + 3],
                "completion_mask": [False, True],
                "reference_logprob": -0.5 - index,
                "reference_logprobs": [0.0, -0.5 - index],
                "reference_logprob_source": "policy_rescore",
                "state_prefix_length": 1,
            }
            for index, _sample in enumerate(samples)
        ]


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


def judged_row(query_id: str, rollout_index: int, checkpoint_id: str = "step-00001") -> dict:
    return {
        "policy_checkpoint_id": checkpoint_id,
        "policy_checkpoint_path": checkpoint_id,
        "rollout_index": rollout_index,
        "trainable_sample_count": 1,
        "query_id": query_id,
        "query": "question",
        "status": "completed",
        "final_answer": "done",
        "summary_turns": [],
        "turn_records": [
            {
                "query_id": query_id,
                "turn_id": "tool-1",
                "kind": "tool",
                "prompt": "tool prompt",
                "completion": '{"tool_name": "search", "arguments": {"query": "question"}}',
            },
            {
                "query_id": query_id,
                "turn_id": "final-answer",
                "kind": "final_answer",
                "prompt": "prompt",
                "completion": '{"tool_name": "finish", "arguments": {"answer": "done"}}',
            },
        ],
        "trajectory_records": [
            {
                "schema_version": 3,
                "query_id": query_id,
                "turn_id": "trajectory-1",
                "kind": "trajectory",
                "termination_kind": "final_answer",
                "messages": [
                    {"role": "system", "content": "instructions"},
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "reasoning and search"},
                    {"role": "user", "content": "search result"},
                    {"role": "assistant", "content": "reasoning and answer"},
                ],
                "prompt": "debug transcript",
            }
        ],
        "turn_rewards": {"trajectory-1": 1.0},
        "judge": {"outcome": "correct_answer", "parse_error": False},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def summary_interval_row(query_id: str = "q1") -> dict:
    row = judged_row(query_id, 0)
    row["summary_turns"] = ["summary-1"]
    record = row["trajectory_records"][0]
    record["termination_kind"] = "compaction"
    record["turn_ids"] = ["tool-1", "summary-1"]
    record["collection_tokens"] = {
        "version": 2,
        "full_token_ids": [10, 11, 20, 21],
        "assistant_token_mask": [False, True, False, True],
        "generations": [
            {
                "prompt_token_ids": [10],
                "completion_token_ids": [11],
                "full_token_ids": [10, 11],
                "completion_token_logprobs": [-0.1],
                "logprobs_mode": "full_vocab_raw_logprobs",
            },
            {
                "prompt_token_ids": [10, 11, 20],
                "completion_token_ids": [21],
                "full_token_ids": [10, 11, 20, 21],
                "completion_token_logprobs": [-0.3],
                "logprobs_mode": "full_vocab_raw_logprobs",
            },
        ],
    }
    return row


def test_native_cache_masks_only_compaction_generation_for_ablation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    write_jsonl(judged_path, [summary_interval_row()])
    config = train_config(tmp_path)
    config.training.train_compaction_tokens = False

    run_cache_step(
        config,
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=FakeScorer(),
    )

    cache = json.loads(output_path.read_text(encoding="utf-8"))["trajectory_records"][0][
        "training_cache"
    ]
    assert cache["input_ids"] == [10, 11, 20]
    assert cache["labels"] == [11, 20, 21]
    assert cache["completion_mask"] == [True, False, False]
    assert cache["reference_logprobs"] == [-0.1, 0.0, -0.3]
    assert cache["reference_logprob"] == -0.1
    assert cache["loss_mask_policy"] == "tool_calls_only"
    assert is_training_cache_current(cache, train_compaction_tokens=False)
    assert not is_training_cache_current(cache, train_compaction_tokens=True)


def test_fallback_cache_uses_same_compaction_mask() -> None:
    row = summary_interval_row()
    payload = {
        "version": TOKEN_CACHE_VERSION,
        "input_ids": [10, 11, 20],
        "labels": [11, 20, 21],
        "completion_mask": [True, False, True],
        "reference_logprob": -0.2,
        "reference_logprobs": [-0.1, 0.0, -0.3],
        "reference_logprob_source": "policy_rescore",
        "state_prefix_length": 1,
    }

    cached = _attach_training_caches(
        row,
        cache_payloads=[payload],
        checkpoint_id="step-00001",
        train_compaction_tokens=False,
    )

    cache = cached["trajectory_records"][0]["training_cache"]
    assert cache["completion_mask"] == [True, False, False]
    assert cache["reference_logprob"] == -0.1
    assert cache["loss_mask_policy"] == "tool_calls_only"


def summary_only_row(query_id: str = "q1") -> dict:
    """A row whose only trajectory record is a pure summary generation."""
    row = judged_row(query_id, 0)
    row["summary_turns"] = ["summary-1"]
    record = row["trajectory_records"][0]
    record["termination_kind"] = "compaction"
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
    return row


def test_attach_training_caches_skips_excluded_summary_only_record() -> None:
    row = summary_only_row()
    payload = {
        "version": TOKEN_CACHE_VERSION,
        "input_ids": [10, 11],
        "labels": [11, 21],
        "completion_mask": [False, True],
        "reference_logprob": -0.3,
        "reference_logprobs": [0.0, -0.3],
        "reference_logprob_source": "policy_rescore",
        "state_prefix_length": 1,
    }

    cached = _attach_training_caches(
        row,
        cache_payloads=[payload],
        checkpoint_id="step-00001",
        train_compaction_tokens=False,
    )

    assert "training_cache" not in cached["trajectory_records"][0]


def test_value_training_retains_summary_only_record_as_critic_only_state() -> None:
    row = summary_only_row()
    payload = {
        "version": TOKEN_CACHE_VERSION,
        "input_ids": [10, 11],
        "labels": [11, 21],
        "completion_mask": [False, True],
        "reference_logprob": -0.3,
        "reference_logprobs": [0.0, -0.3],
        "reference_logprob_source": "policy_rescore",
        "state_prefix_length": 2,
    }

    cached = _attach_training_caches(
        row,
        cache_payloads=[payload],
        checkpoint_id="step-00001",
        train_compaction_tokens=False,
        retain_critic_only_states=True,
    )

    cache = cached["trajectory_records"][0]["training_cache"]
    assert cache["completion_mask"] == [False, False]
    assert cache["reference_logprob"] == 0.0
    assert cache["critic_only"] is True
    assert _row_has_current_training_cache(
        cached,
        train_compaction_tokens=False,
        retain_critic_only_states=True,
    )


def test_summary_only_row_counts_as_current_cache_under_ablation() -> None:
    row = summary_only_row()

    assert _row_has_current_training_cache(row, train_compaction_tokens=False)
    assert not _row_has_current_training_cache(row, train_compaction_tokens=True)
    _validate_cached_row(
        row,
        index=1,
        expected_checkpoint_id="step-00001",
        train_compaction_tokens=False,
    )


def test_cache_step_excludes_summary_only_record_from_training(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    write_jsonl(judged_path, [summary_only_row()])
    config = train_config(tmp_path)
    config.training.train_compaction_tokens = False
    scorer = FakeScorer()

    run_cache_step(
        config,
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=scorer,
    )

    record = json.loads(output_path.read_text(encoding="utf-8"))["trajectory_records"][0]
    assert "training_cache" not in record
    assert scorer.seen_batches == []


def test_cache_step_writes_training_cache_for_each_interval(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    write_jsonl(judged_path, [judged_row("q1", 0)])
    scorer = FakeScorer()

    run_cache_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=scorer,
    )

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert scorer.seen_batches == [["trajectory-1"]]
    cache = rows[0]["trajectory_records"][0]["training_cache"]
    assert cache["input_ids"] == [1, 2]
    assert cache["version"] == TOKEN_CACHE_VERSION
    assert cache["reference_logprob"] == -0.5
    assert cache["reference_logprobs"] == [0.0, -0.5]
    assert cache["policy_checkpoint_id"] == "step-00001"
    assert cache["completion_mask"] == [False, True]


def test_cache_step_reuses_rollout_native_cache_without_rescoring(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    row = judged_row("q1", 0)
    row["trajectory_records"][0]["collection_tokens"] = {
        "version": 2,
        "full_token_ids": [1, 2],
        "assistant_token_mask": [False, True],
        "generations": [
            {
                "prompt_token_ids": [1],
                "completion_token_ids": [2],
                "full_token_ids": [1, 2],
                "completion_token_logprobs": [-0.25],
                "logprobs_mode": "full_vocab_raw_logprobs",
            }
        ],
    }
    write_jsonl(judged_path, [row])
    scorer = FakeScorer()

    run_cache_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=scorer,
    )

    cached_row = json.loads(output_path.read_text(encoding="utf-8"))
    cache = cached_row["trajectory_records"][0]["training_cache"]
    assert scorer.seen_batches == []
    assert cache["reference_logprob_source"] == "vllm_raw_rollout"
    assert cache["policy_checkpoint_id"] == "step-00001"


def test_cache_step_resume_skips_completed_cached_rows(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    rows = [judged_row("q1", 0), judged_row("q2", 1)]
    write_jsonl(judged_path, rows)
    first_cached = judged_row("q1", 0)
    for record in first_cached["trajectory_records"]:
        record["training_cache"] = {
            "version": TOKEN_CACHE_VERSION,
            "input_ids": [1],
            "labels": [2],
            "completion_mask": [True],
            "reference_logprob": -0.1,
            "reference_logprobs": [-0.1],
            "reference_logprob_source": "policy_rescore",
            "state_prefix_length": 1,
        }
    write_jsonl(output_path, [first_cached])
    scorer = FakeScorer()

    run_cache_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=scorer,
        resume=True,
    )

    cached_rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert scorer.seen_batches == [["trajectory-1"]]
    assert [(row["query_id"], row["rollout_index"]) for row in cached_rows] == [("q1", 0), ("q2", 1)]
    assert cached_rows[0]["trajectory_records"][0]["training_cache"]["version"] == TOKEN_CACHE_VERSION
    assert cached_rows[1]["trajectory_records"][0]["training_cache"]["version"] == TOKEN_CACHE_VERSION


def test_cache_step_resume_rewrites_old_cached_rows_to_current_version(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    judged_path = tmp_path / "judged.jsonl"
    output_path = tmp_path / "cached.jsonl"
    row = judged_row("q1", 0)
    write_jsonl(judged_path, [row])
    existing_cached = judged_row("q1", 0)
    for record in existing_cached["trajectory_records"]:
        record["training_cache"] = {
            "version": 2,
            "input_ids": [1],
            "labels": [2],
            "completion_mask": [True],
            "reference_logprob": -0.1,
        }
    write_jsonl(output_path, [existing_cached])
    scorer = FakeScorer()

    run_cache_step(
        train_config(tmp_path),
        checkpoint_path=checkpoint,
        rollout_path=judged_path,
        output_path=output_path,
        scorer=scorer,
        resume=True,
    )

    cached_rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert scorer.seen_batches == [["trajectory-1"]]
    assert len(cached_rows) == 1
    assert cached_rows[0]["trajectory_records"][0]["training_cache"]["version"] == TOKEN_CACHE_VERSION
    assert cached_rows[0]["trajectory_records"][0]["training_cache"]["reference_logprobs"] == [0.0, -0.5]


def test_cache_step_rejects_raw_unjudged_rows(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    checkpoint.mkdir(parents=True)
    raw_path = tmp_path / "raw.jsonl"
    output_path = tmp_path / "cached.jsonl"
    row = judged_row("q1", 0)
    del row["turn_rewards"]
    write_jsonl(raw_path, [row])

    try:
        run_cache_step(
            train_config(tmp_path),
            checkpoint_path=checkpoint,
            rollout_path=raw_path,
            output_path=output_path,
            scorer=FakeScorer(),
        )
    except ValueError as exc:
        assert "missing turn_rewards" in str(exc)
    else:
        raise AssertionError("Expected raw rows to be rejected")


def test_build_cache_scorer_uses_behavior_checkpoint_and_training_limit(tmp_path, monkeypatch):
    config = train_config(tmp_path)
    config.training.max_sequence_length = 1024
    monkeypatch.setattr("self_summarization_agent.cache_step.PolicyCacheScorer",
                        lambda model, limit: (model, limit))
    model, limit = build_cache_scorer(config, checkpoint_path=tmp_path)
    assert model.model_path == str(tmp_path.resolve())
    assert limit == 1024


def test_resume_rescores_legacy_cache_and_keeps_trusted_interval(tmp_path):
    from copy import deepcopy
    import pytest
    from self_summarization_agent.train_step import samples_from_rollout_rows
    from self_summarization_agent.trajectory import build_rollout_native_training_cache

    row = summary_interval_row()
    stale = row["trajectory_records"][0]
    evidence = stale["collection_tokens"]
    stale["training_cache"] = build_rollout_native_training_cache(evidence)
    trusted = deepcopy(stale)
    trusted["turn_id"] = "trajectory-2"
    row["trajectory_records"].append(trusted)
    row["turn_rewards"]["trajectory-2"] = 1.0
    row["trainable_sample_count"] = 2
    stale["training_cache"]["logprobs_mode"] = "raw_logprobs"
    for generation in evidence["generations"]:
        generation["logprobs_mode"] = "raw_logprobs"
    assert build_rollout_native_training_cache(evidence) is None
    assert not _row_has_current_training_cache(row)
    with pytest.raises(ValueError, match="unverified full-vocabulary"):
        samples_from_rollout_rows([row], expected_checkpoint_id="step-00001")

    class ExactScorer:
        def cache_samples(self, samples):
            sample, = samples
            assert sample.turn_id == stale["turn_id"] and sample.collection_full_token_ids == [10, 11, 20, 21]
            return [{**trusted["training_cache"], "reference_logprob_source": "policy_rescore",
                     "reference_logprobs": [-1.0, 0.0, -3.0], "reference_logprob": -2.0}]

    checkpoint = tmp_path / "step-00001"
    checkpoint.mkdir()
    judged, cached = tmp_path / "judged", tmp_path / "cached"
    write_jsonl(judged, [row])
    write_jsonl(cached, [row])
    original = judged.read_bytes()
    run_cache_step(train_config(tmp_path), checkpoint_path=checkpoint, rollout_path=judged,
                   output_path=cached, scorer=ExactScorer(), resume=True)
    repaired = json.loads(cached.read_text())
    first, second = samples_from_rollout_rows([repaired], expected_checkpoint_id=checkpoint.name)
    assert first.reference_logprobs == [-1.0, 0.0, -3.0]
    assert first.reference_logprob_source == "policy_rescore"
    assert second.reference_logprob_source == "vllm_raw_rollout"
    assert repaired["trajectory_records"][0]["collection_tokens"] == evidence
    assert judged.read_bytes() == original


def test_batched_cache_preserves_sparse_logits_and_input_order():
    from types import SimpleNamespace

    import pytest
    import torch
    from self_summarization_agent.cache_scorer import PolicyCacheScorer
    from self_summarization_agent.trajectory import RLSample

    class ToyPolicy(torch.nn.Module):
        device = "cpu"

        def forward(self, input_ids, attention_mask=None, logits_to_keep=None, use_cache=False):
            batches.append((len(input_ids), len(logits_to_keep)))
            if len(input_ids) > 1:
                assert attention_mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
            states = input_ids.cumsum(1)[:, logits_to_keep]
            logits = -(states.unsqueeze(-1) - torch.arange(32)).float().abs()
            return SimpleNamespace(logits=logits)

    samples = [
        RLSample(query_id="q", turn_id=str(i), prompt="", completion="", reward=1,
                 trainable_kind="final_answer", state_prefix_length=1,
                 collection_full_token_ids=list(range(1, len(mask) + 1)),
                 collection_assistant_token_mask=mask)
        for i, mask in enumerate([[False, True, False, False, True], [False, False, True, True],
                                  [False, True, False, True, False, True, True, True, True, True]])
    ]
    scorer = PolicyCacheScorer.__new__(PolicyCacheScorer)
    scorer.model = ToyPolicy()
    scorer.model_config = SimpleNamespace(require_exact_token_ids=True, enable_thinking=True)
    scorer.tokenizer = SimpleNamespace(pad_token_id=0)
    scorer.max_sequence_length = 10
    batches = []
    import runpy
    batched_scores = runpy.run_path(str(Path(__file__).parents[1] / "scripts/benchmark_cache.py"))["batched_scores"]
    reference = [row["reference_logprobs"] for row in scorer.cache_samples(samples)]
    batches.clear()
    assert batched_scores(scorer, samples, 8, 8) == reference
    assert batches == [(2, 4), (1, 7)]
    batches.clear()
    assert batched_scores(scorer, samples, 8, 7) == reference
    assert all(size == 1 for size, _ in batches)
    scorer.max_sequence_length = 8
    with pytest.raises(ValueError, match="never truncated"):
        batched_scores(scorer, samples, 8, 8)


def test_compressed_cache_resume_appends_only_missing_rows(tmp_path: Path) -> None:
    from self_summarization_agent.jsonl_io import append_jsonl, load_rollout_rows

    checkpoint = tmp_path / "step-00001"
    checkpoint.mkdir()
    judged = tmp_path / "judged.jsonl.xz"
    cached = tmp_path / "cached.jsonl.xz"
    scorer = FakeScorer()
    args = dict(checkpoint_path=checkpoint, rollout_path=judged, output_path=cached, scorer=scorer)
    append_jsonl(judged, judged_row("q1", 0))
    run_cache_step(train_config(tmp_path), **args)
    prefix = cached.read_bytes()
    inode = cached.stat().st_ino
    append_jsonl(judged, judged_row("q2", 1))
    run_cache_step(train_config(tmp_path), resume=True, **args)
    assert cached.stat().st_ino == inode
    assert cached.read_bytes().startswith(prefix)
    assert [r["query_id"] for r in load_rollout_rows(cached)] == ["q1", "q2"]
    assert scorer.seen_batches == [["trajectory-1"], ["trajectory-1"]]
