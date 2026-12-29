from __future__ import annotations

import json
import random
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from self_summarization_agent.jsonl_io import append_jsonl as append_jsonl
from self_summarization_agent.models import RuntimeResult
from self_summarization_agent.rewards import BINARY_REWARD
from self_summarization_agent.runtime import EpisodeRuntime


def seed_everything(seed: int) -> None:
    random.seed(seed)


def utc_timestamp() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def iter_batches(items: list[Any], batch_size: int):
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def write_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def serialize_runtime_result(
    result: RuntimeResult,
    *,
    query_text: str,
    judge: dict[str, Any] | None = None,
    include_rewards: bool = True,
    reward_profile: str = BINARY_REWARD,
) -> dict[str, Any]:
    payload = {
        "query_id": result.query_id,
        "query": query_text,
        "status": result.status,
        "final_answer": result.final_answer,
        "summary_turns": list(result.summary_turns),
        "turn_records": list(result.turn_records),
        "trajectory_records": list(result.trajectory_records),
        "retrieved_docids": list(result.retrieved_docids),
        "tool_call_counts": dict(result.tool_call_counts),
        "token_usage": dict(result.token_usage),
        "judge": judge,
    }
    if result.verification is not None:
        payload["verification"] = result.verification
    if include_rewards:
        payload["reward_profile"] = reward_profile
        payload["turn_rewards"] = dict(result.turn_rewards)
    return payload


def build_runtime(
    generator: Any,
    backend: Any,
    runtime_config: Any,
) -> EpisodeRuntime:
    token_counter = getattr(generator, "count_tokens", None)
    if token_counter is None:
        token_counter = lambda text: len(text.split())
    from self_summarization_agent.swe_smith import SweSmithBackend, SweSmithRuntime

    runtime_type = SweSmithRuntime if isinstance(backend, SweSmithBackend) else EpisodeRuntime
    return runtime_type(
        model=generator,
        backend=backend,
        context_threshold_tokens=runtime_config.context_threshold_tokens,
        max_context_tokens=runtime_config.max_context_tokens,
        max_summary_tokens=runtime_config.max_summary_tokens,
        max_tool_calls=runtime_config.tool_budget,
        generated_token_budget=runtime_config.generated_token_budget,
        max_compactions=getattr(runtime_config, "max_compactions", None),
        force_answer_at_compaction_limit=getattr(runtime_config, "force_answer_at_compaction_limit", False),
        token_counter=token_counter,
        tool_execution_timeout_seconds=getattr(
            runtime_config, "tool_execution_timeout_seconds", 600
        ),
    )


def dataclass_to_jsonable(instance: Any) -> Any:
    if is_dataclass(instance):
        return asdict(instance)
    return instance
