from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Full
import random
import time
from typing import Any

from self_summarization_agent.jsonl_io import open_jsonl
from self_summarization_agent.bcplus_backend import build_backend
from self_summarization_agent.checkpoints import checkpoint_id_from_path, resolve_latest_checkpoint
from self_summarization_agent.config import (
    load_train_config,
    parse_cli_overrides,
    resolved_rollout_runtime,
    resolved_rollout_sampling_profile,
    sampling_profile_id,
)
from self_summarization_agent.dataset import QueryExample, load_query_examples, split_train_eval_examples
from self_summarization_agent.generation import build_generator
from self_summarization_agent.collection_contract import collection_profile_id as _collection_profile_id, saved_collection_profile
from self_summarization_agent.token_stream import TITO_CONTRACT, TITO_COLLECTION_VERSION
from self_summarization_agent.trajectory import _extract_collection_tokens
from self_summarization_agent.judge import RewardJudge
from self_summarization_agent.judge_step import judge_rollout_rows
from self_summarization_agent.judge_worker import READY, SHUTDOWN, run_judge_worker
from self_summarization_agent.launcher_utils import (
    append_jsonl,
    build_runtime,
    ensure_dir,
    iter_batches,
    serialize_runtime_result,
)
from self_summarization_agent.rewards import (
    BINARY_REWARD,
    apply_terminal_reward,
    assign_runtime_rewards,
    trainable_turn_ids_from_records,
    validate_reward_profile,
)
from self_summarization_agent.trajectory import (
    COLLECTION_TOKEN_VERSION,
    LEGACY_COLLECTION_TOKEN_VERSION,
    extract_trainable_samples,
    validate_trajectory_schema,
)


def apply_judged_rewards(result, example: QueryExample, judge: Any, *, reward_profile=BINARY_REWARD) -> dict[str, Any]:
    trainable_turn_ids = trainable_turn_ids_from_records(result.trajectory_records)
    runtime_rewards = assign_runtime_rewards(result.status, trainable_turn_ids)
    if runtime_rewards is not None:
        result.turn_rewards = runtime_rewards
        return {"outcome": result.status, "judge_prompt": None, "judge_response": None, "parse_error": False}
    decision = judge.evaluate(example, result.status, result.final_answer or "")
    result.turn_rewards = apply_terminal_reward(
        outcome=decision.outcome,
        reward_profile=reward_profile,
        forced_answer_reasons=result.token_usage.get("forced_answer_reasons", ()),
        trainable_turn_ids=trainable_turn_ids,
    )
    return {
        "outcome": decision.outcome,
        "judge_prompt": decision.judge_prompt,
        "judge_response": decision.judge_response,
        "parse_error": decision.parse_error,
    }


def _load_completed_rollout_keys(
    rollout_path: Path,
    *,
    checkpoint_id: str,
    expected_keys: set[tuple[str, int]],
    expected_sampling_profile_id: str | None = None,
    require_exact_token_ids: bool = False,
    expected_collection_profile_id: str | None = None,
    expected_reward_profile: str | None = None,
) -> set[tuple[str, int]]:
    if not rollout_path.exists():
        return set()

    completed_keys: set[tuple[str, int]] = set()
    with open_jsonl(rollout_path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid rollout JSON on line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Rollout row {line_number} must be a JSON object")
            if expected_reward_profile is not None and "turn_rewards" in row:
                validate_reward_profile(row, expected_reward_profile)
            row_checkpoint_id = row.get("policy_checkpoint_id")
            if row_checkpoint_id != checkpoint_id:
                raise ValueError(
                    f"Cannot resume {rollout_path}: line {line_number} has checkpoint "
                    f"{row_checkpoint_id!r}, expected {checkpoint_id!r}"
                )
            query_id = row.get("query_id")
            rollout_index = row.get("rollout_index")
            if not isinstance(query_id, str) or not isinstance(rollout_index, int):
                raise ValueError(f"Rollout row {line_number} is missing query_id or rollout_index")
            key = (query_id, rollout_index)
            if key not in expected_keys:
                raise ValueError(
                    f"Cannot resume {rollout_path}: line {line_number} contains unexpected rollout key {key!r}"
                )
            if (
                expected_sampling_profile_id is not None
                and row.get("sampling_profile_id") != expected_sampling_profile_id
            ):
                raise ValueError(
                    f"Cannot resume {rollout_path}: line {line_number} has sampling profile "
                    f"{row.get('sampling_profile_id')!r}, expected {expected_sampling_profile_id!r}"
                )
            trajectory_records = row.get("trajectory_records")
            if expected_collection_profile_id is not None and row.get("collection_profile_id") != expected_collection_profile_id:
                raise ValueError(f"Cannot resume {rollout_path}: collection contract changed; use a fresh output lineage")
            validate_trajectory_schema(
                trajectory_records,
                context=f"Cannot resume {rollout_path}: line {line_number}",
            )
            if require_exact_token_ids:
                assert isinstance(trajectory_records, list)
                if not trajectory_records:
                    raise ValueError(
                        f"Cannot resume {rollout_path}: line {line_number} has no trajectory records "
                        "for exact-token collection"
                    )
                for record_index, record in enumerate(trajectory_records):
                    collection_tokens = record.get("collection_tokens") if isinstance(record, dict) else None
                    if not isinstance(collection_tokens, dict):
                        raise ValueError(
                            f"Cannot resume {rollout_path}: line {line_number} trajectory "
                            f"{record_index + 1} is missing exact collection_tokens"
                        )
                    full_ids = collection_tokens.get("full_token_ids")
                    assistant_mask = collection_tokens.get("assistant_token_mask")
                    generations = collection_tokens.get("generations")
                    if (
                        collection_tokens.get("version")
                        not in {LEGACY_COLLECTION_TOKEN_VERSION, COLLECTION_TOKEN_VERSION, TITO_COLLECTION_VERSION}
                        or not isinstance(full_ids, list)
                        or not isinstance(assistant_mask, list)
                        or not isinstance(generations, list)
                        or not generations
                        or len(full_ids) != len(assistant_mask)
                        or not all(
                            isinstance(token_id, int) and not isinstance(token_id, bool)
                            for token_id in full_ids
                        )
                        or not all(isinstance(mask_value, bool) for mask_value in assistant_mask)
                    ):
                        raise ValueError(
                            f"Cannot resume {rollout_path}: line {line_number} trajectory "
                            f"{record_index + 1} has invalid exact collection_tokens"
                        )
                    _extract_collection_tokens(record, turn_id=str(record.get("turn_id")))
                    if expected_collection_profile_id is not None and collection_tokens.get("version") != TITO_COLLECTION_VERSION:
                        raise ValueError("Cannot resume TITO collection from legacy token records")
            completed_keys.add(key)
    return completed_keys


def _example_payload(example: QueryExample) -> dict[str, Any]:
    return {
        "query_id": example.query_id,
        "query": example.query,
        "answer": example.answer,
    }


def _configured_task_count(config, *, split: str) -> tuple[int | None, str | None]:
    if split == "train":
        if config.collection.train_task_count is not None:
            return config.collection.train_task_count, "collection.train_task_count"
        if config.training.rollout_query_count is not None:
            return config.training.rollout_query_count, "training.rollout_query_count"
        return None, None
    if split == "eval":
        if config.collection.eval_task_count is not None:
            return config.collection.eval_task_count, "collection.eval_task_count"
        return None, None
    raise ValueError(f"Unsupported rollout split: {split}")


def _select_collection_examples(
    examples: list[QueryExample],
    *,
    task_count: int | None,
    task_count_key: str | None,
    split: str,
    seed: int,
) -> list[QueryExample]:
    if task_count is None:
        return examples
    if task_count < 1:
        raise ValueError(f"{task_count_key} must be at least 1, got {task_count}")
    if task_count > len(examples):
        raise ValueError(
            f"{task_count_key} cannot exceed available {split} queries: "
            f"{task_count} > {len(examples)}"
        )
    if split == "train":
        return random.Random(seed).sample(examples, task_count)
    return examples[:task_count]


class _InProcessOverlapJudgeClient:
    def __init__(self, *, judge: Any, checkpoint_id: str, reward_profile=BINARY_REWARD) -> None:
        self.reward_profile = reward_profile
        self.judge = judge
        self.checkpoint_id = checkpoint_id
        self.completed_rows: list[dict[str, Any]] = []

    def submit(self, rows: list[dict[str, Any]], examples: list[QueryExample]) -> None:
        examples_by_query_id = {example.query_id: example for example in examples}
        self.completed_rows.extend(
            judge_rollout_rows(
                rows,
                judge=self.judge,
                reward_profile=self.reward_profile,
                examples_by_query_id=examples_by_query_id,
                expected_checkpoint_id=self.checkpoint_id,
            )
        )

    def drain_available(self) -> list[dict[str, Any]]:
        rows = self.completed_rows
        self.completed_rows = []
        return rows

    def finish(self) -> list[dict[str, Any]]:
        return self.drain_available()

    def metrics(self) -> dict:
        return {}

    def close(self) -> None:
        return


class _SubprocessOverlapJudgeClient:
    def __init__(
        self,
        *,
        config_path: str,
        overrides: list[str],
        checkpoint_id: str,
        queue_max_batches: int = 8,
        drain_timeout_seconds: float = 600,
    ) -> None:
        context = mp.get_context("spawn")
        self.request_queue = context.Queue(maxsize=max(1, queue_max_batches))
        self.response_queue = context.Queue()
        self.process = context.Process(
            target=run_judge_worker,
            kwargs={
                "config_path": config_path,
                "overrides": overrides,
                "request_queue": self.request_queue,
                "response_queue": self.response_queue,
            },
        )
        self.process.start()
        # Wait for worker to signal successful initialization (model load).
        # Poll child liveness while waiting: a startup crash (e.g. engine OOM)
        # kills the child without a queue signal, and a plain blocking get would
        # otherwise sit out the full timeout on a dead process.
        startup_deadline = time.monotonic() + 600
        signal: Any | None = None
        while time.monotonic() < startup_deadline:
            try:
                signal = self.response_queue.get(timeout=1)
                break
            except Empty:
                if not self.process.is_alive():
                    exit_code = self.process.exitcode
                    self.process.kill()
                    self.process.join(timeout=30)
                    raise RuntimeError(
                        f"Overlap judge worker exited during startup "
                        f"(exit_code={exit_code})"
                    )
        else:
            self.process.kill()
            self.process.join(timeout=30)
            raise RuntimeError(
                "Overlap judge worker failed to initialize within 600s startup timeout"
            )
        if isinstance(signal, dict) and "error" in signal:
            self.process.kill()
            self.process.join(timeout=30)
            raise RuntimeError(
                "Overlap judge worker failed during startup:\n"
                f"{signal.get('traceback') or signal.get('error')}"
            )
        if not self.process.is_alive():
            raise RuntimeError(
                f"Overlap judge worker exited during startup "
                f"(exit_code={self.process.exitcode})"
            )
        if signal != READY:
            self.process.kill()
            self.process.join(timeout=30)
            raise RuntimeError(
                f"Unexpected startup signal from overlap judge worker: {signal!r}"
            )
        self.checkpoint_id = checkpoint_id
        self.next_batch_id = 0
        self.pending_batch_count = 0
        self._drain_timeout_seconds = drain_timeout_seconds
        self._drain_deadline: float | None = None
        self.submitted_row_count = 0
        self.completed_row_count = 0
        self.queue_block_seconds = 0.0

    def _put_request(self, message: dict[str, Any]) -> None:
        if not self.process.is_alive():
            raise RuntimeError(
                f"Overlap judge worker exited "
                f"(exit_code={self.process.exitcode})"
            )
        started = time.monotonic()
        deadline = started + self._drain_timeout_seconds
        while True:
            try:
                self.request_queue.put(message, timeout=5)
                self.queue_block_seconds += time.monotonic() - started
                return
            except Full:
                if not self.process.is_alive():
                    raise RuntimeError(
                        "Overlap judge worker exited while its request queue was full "
                        f"(exit_code={self.process.exitcode})"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out waiting for space in the overlap judge request queue"
                    )

    def submit(self, rows: list[dict[str, Any]], examples: list[QueryExample]) -> None:
        examples_by_query_id = {example.query_id: _example_payload(example) for example in examples}
        self._put_request(
            {
                "batch_id": self.next_batch_id,
                "rows": rows,
                "examples_by_query_id": examples_by_query_id,
                "expected_checkpoint_id": self.checkpoint_id,
            }
        )
        self.next_batch_id += 1
        self.pending_batch_count += 1
        self.submitted_row_count += len(rows)
        if self._drain_deadline is None:
            self._drain_deadline = time.monotonic() + self._drain_timeout_seconds

    def _handle_response(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        self.pending_batch_count -= 1
        if response.get("error"):
            traceback_text = response.get("traceback")
            detail = f"\n{traceback_text}" if traceback_text else ""
            raise RuntimeError(f"Overlap judge worker failed: {response['error']}{detail}")
        rows = response.get("rows")
        if not isinstance(rows, list):
            raise RuntimeError(f"Overlap judge worker returned invalid response: {response!r}")
        self.completed_row_count += len(rows)
        self._drain_deadline = (
            time.monotonic() + self._drain_timeout_seconds
            if self.pending_batch_count
            else None
        )
        return rows

    def _ensure_drain_deadline(self) -> None:
        if not self.pending_batch_count:
            self._drain_deadline = None
        elif self._drain_deadline is None:
            self._drain_deadline = time.monotonic() + self._drain_timeout_seconds

    def _check_drain_timeout(self) -> None:
        """Terminate the worker if the drain deadline has passed."""
        if self._drain_deadline is None:
            return
        if time.monotonic() < self._drain_deadline:
            return
        pid = self.process.pid
        print(
            f"[overlap_judge] Drain timeout ({self._drain_timeout_seconds:.0f}s) "
            f"reached with {self.pending_batch_count} batch(es) still pending. "
            f"Terminating judge worker (pid={pid}). "
            f"Missing batches will be re-generated on --resume.",
            flush=True,
        )
        self.process.terminate()
        self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=10)

    def drain_available(self) -> list[dict[str, Any]]:
        self._ensure_drain_deadline()
        # Reset the deadline so slow-but-healthy workers aren't terminated
        # based on a deadline that was set long ago on the first submit.
        if self.pending_batch_count:
            self._drain_deadline = time.monotonic() + self._drain_timeout_seconds
        rows: list[dict[str, Any]] = []
        while self.pending_batch_count:
            try:
                response = self.response_queue.get_nowait()
            except Empty:
                if not self.process.is_alive():
                    raise RuntimeError(
                        "Overlap judge worker exited before returning all batches "
                        f"(exit_code={self.process.exitcode})"
                    )
                self._check_drain_timeout()
                if not self.process.is_alive():
                    break
                break
            rows.extend(self._handle_response(response))
        return rows

    def finish(self) -> list[dict[str, Any]]:
        # Reset the deadline so that finish() always gives the worker a full
        # timeout window starting *now*, rather than inheriting a deadline
        # set during an earlier streaming loop that may have already elapsed.
        if self.pending_batch_count:
            self._drain_deadline = time.monotonic() + self._drain_timeout_seconds
        rows: list[dict[str, Any]] = []
        while self.pending_batch_count:
            try:
                response = self.response_queue.get(timeout=5)
            except Empty:
                if not self.process.is_alive():
                    raise RuntimeError(
                        "Overlap judge worker exited before returning all batches "
                        f"(exit_code={self.process.exitcode})"
                    )
                self._check_drain_timeout()
                if not self.process.is_alive():
                    break
                continue
            rows.extend(self._handle_response(response))
        return rows

    def metrics(self) -> dict[str, Any]:
        return {
            "submitted_rows": self.submitted_row_count,
            "completed_rows": self.completed_row_count,
            "pending_batches": self.pending_batch_count,
            "queue_block_seconds": self.queue_block_seconds,
        }

    def close(self) -> None:
        if self.process.is_alive():
            try:
                self.request_queue.put(SHUTDOWN, timeout=5)
            except Full:
                pass
            else:
                self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=10)


def _build_overlap_judge_client(
    *,
    judge: Any | None,
    config_path: str | Path | None,
    overrides: list[str],
    checkpoint_id: str,
    queue_max_batches: int = 8,
    reward_profile=BINARY_REWARD,
) -> Any:
    if judge is not None:
        return _InProcessOverlapJudgeClient(judge=judge, checkpoint_id=checkpoint_id, reward_profile=reward_profile)
    if config_path is None:
        raise ValueError("config_path is required when overlap judging without an injected judge")
    return _SubprocessOverlapJudgeClient(
        config_path=str(config_path),
        overrides=overrides,
        checkpoint_id=checkpoint_id,
        queue_max_batches=queue_max_batches,
    )


def build_collection_backend(config, worker_url=None):
    if config.benchmark.name == "swe_smith":
        from self_summarization_agent.swe_smith import SweSmithBackend
        return SweSmithBackend.from_config(config)
    return build_backend(config.experiment.bc_plus_root, config.retrieval, worker_url=worker_url)


def _build_rollout_generator(config, checkpoint: Path, *, split: str, collect_engine_metrics=False) -> Any:
    if config.rollout.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu_id) for gpu_id in config.rollout.gpu_ids)
    sampling_profile = resolved_rollout_sampling_profile(config, split=split)
    rollout_model_config = replace(
        config.model,
        backend=config.rollout.backend,
        model_path=str(checkpoint),
        max_new_tokens=sampling_profile["max_new_tokens"],
        temperature=sampling_profile["temperature"],
        top_p=sampling_profile["top_p"],
        do_sample=sampling_profile["do_sample"],
        tensor_parallel_size=config.rollout.tensor_parallel_size,
        attention_backend=config.rollout.attention_backend,
        max_model_len=config.rollout.max_model_len
        if config.rollout.max_model_len is not None
        else config.model.max_model_len,
        language_model_only=True,
        enable_prefix_caching=config.rollout.enable_prefix_caching,
        api_base_url=config.rollout.api_base_url,
        api_model=config.rollout.api_model,
        api_key_env=config.rollout.api_key_env,
        api_timeout_seconds=config.rollout.api_timeout_seconds,
        api_max_retries=config.rollout.api_max_retries,
        api_max_concurrency=config.rollout.max_concurrent_episodes,
        api_extra_body=dict(config.rollout.api_extra_body),
        require_exact_token_ids=config.rollout.require_exact_token_ids,
    )
    # Seed the engine once. A fixed SamplingParams.seed on every request
    # would make identical prompts within a rollout group sample identically.
    seed = getattr(config.rollout, "sampling_seed", None)
    engine_options = {"engine_seed": seed} if seed is not None else {}
    if collect_engine_metrics:
        engine_options["collect_engine_metrics"] = True
    if config.rollout.browsecomp_native_tools or config.benchmark.name == "swe_smith":
        engine_options["native_tools"] = True
    generator = build_generator(
        rollout_model_config,
        sampling_extra=sampling_profile["extra_sampling_params"],
        **engine_options,
    )
    if config.rollout.completion_driven:
        generator.completion_driven = True
        generator.completion_window_ms = config.rollout.completion_window_ms
        generator.overlap_retrieval = config.rollout.overlap_retrieval
    return generator


@contextmanager
def _temporary_sampling_profile(generator: Any, profile: dict[str, Any]):
    previous: dict[str, Any] = {}
    for field_name in ("max_new_tokens", "temperature", "top_p", "do_sample"):
        if not hasattr(generator, field_name):
            continue
        previous[field_name] = getattr(generator, field_name)
        setattr(generator, field_name, profile[field_name])
    extra_sampling_params = dict(profile["extra_sampling_params"])
    if hasattr(generator, "api_extra_body"):
        previous["api_extra_body"] = getattr(generator, "api_extra_body")
        api_extra_body = dict(profile["api_extra_body"])
        api_extra_body.update(extra_sampling_params)
        generator.api_extra_body = api_extra_body
    elif hasattr(generator, "sampling_extra"):
        previous["sampling_extra"] = getattr(generator, "sampling_extra")
        generator.sampling_extra = extra_sampling_params
    try:
        yield
    finally:
        for field_name, value in previous.items():
            setattr(generator, field_name, value)


def collect_rollouts(
    config,
    *,
    checkpoint_path: str | Path,
    output_path: str | Path,
    examples: list[QueryExample] | None = None,
    backend: Any | None = None,
    generator: Any | None = None,
    judge: Any | None = None,
    resume: bool = False,
    judge_inline: bool = False,
    judged_output_path: str | Path | None = None,
    overlap_judge: bool | None = None,
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    sample_seed: int | None = None,
    split: str = "train",
    retrieval_worker_url: str | None = None,
    overlap_judge_client: Any | None = None,
) -> Path:
    if judge_inline and judged_output_path is not None:
        raise ValueError("judge_inline and judged_output_path cannot be used together")
    checkpoint = Path(checkpoint_path).resolve()
    checkpoint_id = checkpoint_id_from_path(checkpoint)
    overrides = list(overrides or [])
    examples = examples or load_query_examples(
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
        raise ValueError(f"Unsupported rollout split: {split}")

    task_count, task_count_key = _configured_task_count(config, split=split)
    seed = config.experiment.seed if sample_seed is None else sample_seed
    selected_examples = _select_collection_examples(
        selected_examples,
        task_count=task_count,
        task_count_key=task_count_key,
        split=split,
        seed=seed,
    )
    if not selected_examples:
        raise ValueError(f"No {split} queries available for rollout collection")

    rollout_path = Path(output_path)
    ensure_dir(rollout_path.parent)
    judged_path = Path(judged_output_path) if judged_output_path is not None else None
    should_overlap_judge = bool(
        judged_path is not None and (config.rollout.overlap_judge if overlap_judge is None else overlap_judge)
    )
    if not should_overlap_judge:
        overlap_judge_client = None

    rollout_group_size = (
        config.evaluation.samples_per_task if split == "eval" else config.training.group_size
    )
    if rollout_group_size < 1:
        group_size_key = (
            "evaluation.samples_per_task" if split == "eval" else "training.group_size"
        )
        raise ValueError(f"{group_size_key} must be at least 1, got {rollout_group_size}")
    sampling_profile = resolved_rollout_sampling_profile(config, split=split)
    profile_id = sampling_profile_id(sampling_profile)
    tito_collection = generator is None or hasattr(generator, "create_token_renderer")
    collection_profile_id = None
    if tito_collection:
        existing_id = saved_collection_profile(rollout_path) if resume else None
        collection_profile_id = _collection_profile_id(config, checkpoint, existing_id=existing_id)
    rollout_requests = [
        (example, rollout_index)
        for example in selected_examples
        for rollout_index in range(rollout_group_size)
    ]
    expected_keys = {(example.query_id, rollout_index) for example, rollout_index in rollout_requests}
    if resume:
        completed_keys = _load_completed_rollout_keys(
            rollout_path,
            checkpoint_id=checkpoint_id,
            expected_keys=expected_keys,
            expected_sampling_profile_id=profile_id if split == "eval" else None,
            expected_collection_profile_id=collection_profile_id,
            expected_reward_profile=config.benchmark.reward_profile,
            require_exact_token_ids=(
                tito_collection or (
                    config.rollout.backend.lower().replace("-", "_") in {"openai", "openai_compatible"}
                    and config.rollout.require_exact_token_ids
                )
            ),
        )
        rollout_requests = [
            (example, rollout_index)
            for example, rollout_index in rollout_requests
            if (example.query_id, rollout_index) not in completed_keys
        ]
        if not rollout_requests:
            return rollout_path
    elif rollout_path.exists():
        rollout_path.unlink()
    if should_overlap_judge:
        ensure_dir(judged_path.parent)
        if not resume and judged_path.exists():
            judged_path.unlink()

    # Build retrieval before narrowing CUDA visibility for the rollout engine. The FAISS backend can
    # load its embedding model on the normal/default device. The overlap judge worker
    # is also started before the parent is restricted to config.rollout.gpu_ids.
    backend = backend or build_collection_backend(config, retrieval_worker_url)
    owns_overlap_judge_client = False
    if should_overlap_judge:
        if config.benchmark.name == "swe_smith":
            overlap_judge_client = _InProcessOverlapJudgeClient(judge=None, checkpoint_id=checkpoint_id)
        elif overlap_judge_client is None:
            overlap_judge_client = _build_overlap_judge_client(
                judge=judge,
                config_path=config_path,
                overrides=overrides,
                checkpoint_id=checkpoint_id,
                queue_max_batches=config.rollout.overlap_queue_max_batches,
                reward_profile=config.benchmark.reward_profile,
            )
            owns_overlap_judge_client = True
    generator = generator or _build_rollout_generator(config, checkpoint, split=split)
    if judge_inline and config.benchmark.name != "swe_smith":
        judge = judge or RewardJudge(build_generator(config.model, judge_config=config.judge))
    try:
        with _temporary_sampling_profile(generator, sampling_profile):
            runtime = build_runtime(generator, backend, resolved_rollout_runtime(config, split=split))
            for request_batch in iter_batches(
                rollout_requests,
                config.rollout.max_concurrent_episodes,
            ):
                results = runtime.run_many(
                    (example.query_id, example.query) for example, _ in request_batch
                )
                overlap_rows: list[dict[str, Any]] = []
                overlap_examples: list[QueryExample] = []
                for (example, rollout_index), result in zip(request_batch, results):
                    judge_payload = None
                    trainable_sample_count = None
                    include_rewards = False
                    if judge_inline and config.benchmark.name != "swe_smith":
                        judge_payload = apply_judged_rewards(result, example, judge, reward_profile=config.benchmark.reward_profile)
                        include_rewards = True
                        trainable_sample_count = len(
                            extract_trainable_samples(
                                result.trajectory_records,
                                result.turn_rewards,
                                reward_profile=config.benchmark.reward_profile,
                                rollout_id=f"{example.query_id}:{rollout_index}",
                            )
                        )
                    row = {
                        "collection_profile_id": collection_profile_id,
                        "collection_contract": TITO_CONTRACT if tito_collection else None,
                        "policy_checkpoint_id": checkpoint_id,
                        "policy_checkpoint_path": str(checkpoint),
                        "rollout_split": split,
                        "rollout_index": rollout_index,
                        "rollout_samples_per_task": rollout_group_size,
                        "sampling_profile": sampling_profile,
                        "sampling_profile_id": profile_id,
                        "trainable_sample_count": trainable_sample_count,
                        **serialize_runtime_result(
                            result,
                            query_text=example.query,
                            judge=(
                                {**judge_payload, "rollout_index": rollout_index}
                                if judge_payload
                                else None
                            ),
                            include_rewards=include_rewards,
                            reward_profile=config.benchmark.reward_profile,
                        ),
                    }
                    if judge_inline and config.benchmark.name == "swe_smith":
                        row, = judge_rollout_rows([row], judge=None, examples_by_query_id={example.query_id: example})
                    append_jsonl(rollout_path, row)
                    if overlap_judge_client is not None:
                        overlap_rows.append(row)
                        overlap_examples.append(example)
                if overlap_judge_client is not None and overlap_rows:
                    overlap_judge_client.submit(overlap_rows, overlap_examples)
                    for judged_row in overlap_judge_client.drain_available():
                        append_jsonl(judged_path, judged_row)
        if overlap_judge_client is not None:
            for judged_row in overlap_judge_client.finish():
                append_jsonl(judged_path, judged_row)
    finally:
        if owns_overlap_judge_client:
            overlap_judge_client.close()
    return rollout_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect one training pass with the configured offline rollout engine.")
    parser.add_argument("--config", required=True, help="Path to the train YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to latest under train dir.")
    parser.add_argument("--latest-root", default=None, help="Directory containing the latest checkpoint pointer.")
    parser.add_argument("--output", required=True, help="Rollout JSONL output path.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append missing rollouts and skip rows already in output.",
    )
    parser.add_argument(
        "--judge-inline",
        action="store_true",
        help="Judge rollouts during collection instead of writing raw rows.",
    )
    parser.add_argument("--judged-output", default=None, help="Optional judged JSONL output path for overlap judging.")
    parser.add_argument(
        "--no-overlap-judge",
        action="store_true",
        help="Do not overlap collection with judging even when judged output is requested.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Seed for per-iteration training-query sampling.",
    )
    parser.add_argument("--split", choices=["train", "eval"], default="train", help="Dataset split to collect.")
    parser.add_argument("--retrieval-worker-url", default=None, help="Use a persistent retrieval worker at this URL.")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config, parse_cli_overrides(args.overrides))
    if args.checkpoint is not None:
        checkpoint = Path(args.checkpoint)
    else:
        latest_root = (
            args.latest_root
            or Path(config.experiment.output_root) / "artifacts" / "train" / config.experiment.name
        )
        checkpoint = resolve_latest_checkpoint(latest_root).path
    rollout_path = collect_rollouts(
        config,
        checkpoint_path=checkpoint,
        output_path=args.output,
        resume=args.resume,
        judge_inline=args.judge_inline,
        judged_output_path=args.judged_output,
        overlap_judge=not args.no_overlap_judge,
        config_path=args.config,
        overrides=args.overrides,
        sample_seed=args.sample_seed,
        split=args.split,
        retrieval_worker_url=args.retrieval_worker_url,
    )
    print(rollout_path)


if __name__ == "__main__":
    main()
