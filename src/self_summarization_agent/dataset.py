from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from self_summarization_agent.config import DatasetConfig


@dataclass(slots=True)
class QueryExample:
    query_id: str
    query: str
    answer: str | None = None


def default_decrypted_path(bc_plus_root: str | Path) -> Path:
    return Path(bc_plus_root) / "data" / "browsecomp_plus_decrypted.jsonl"


def default_queries_tsv_path(bc_plus_root: str | Path) -> Path:
    return Path(bc_plus_root) / "topics-qrels" / "queries.tsv"


def load_query_examples(
    bc_plus_root: str | Path,
    dataset_config: DatasetConfig,
    *,
    require_answers: bool,
    seed: int,
) -> list[QueryExample]:
    decrypted_path = (
        Path(dataset_config.decrypted_path)
        if dataset_config.decrypted_path
        else default_decrypted_path(bc_plus_root)
    )
    if dataset_config.swe_smith_path:
        examples = _load_swe_smith_examples(Path(dataset_config.swe_smith_path))
    elif decrypted_path.exists():
        examples = _load_decrypted_examples(decrypted_path)
    else:
        if require_answers:
            raise FileNotFoundError(
                f"Decrypted dataset not found at {decrypted_path}. Training and judging require answers."
            )
        queries_tsv_path = (
            Path(dataset_config.queries_tsv_path)
            if dataset_config.queries_tsv_path
            else default_queries_tsv_path(bc_plus_root)
        )
        examples = _load_query_tsv(queries_tsv_path)
    # Partitioned datasets always use their own seed, never the experiment seed
    # or the inference-only shuffle flag. Canonicalize before shuffling so file
    # order cannot change membership (or the offset/limit subset).
    partitioned = dataset_config.train_limit is not None
    if partitioned:
        examples = sorted(examples, key=lambda example: example.query_id)
        if len({example.query_id for example in examples}) != len(examples):
            raise ValueError("Train/eval splitting requires unique query_id values")
    return slice_examples(
        examples,
        offset=dataset_config.offset,
        limit=dataset_config.limit,
        shuffle=True if partitioned else dataset_config.shuffle,
        seed=dataset_config.split_seed if partitioned else seed,
    )


def _load_swe_smith_examples(path: Path) -> list[QueryExample]:
    # The environment reads the grading fields privately at reset. Never put
    # test names, gold patches or solutions in QueryExample or worker payloads.
    examples = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in ("instance_id", "problem_statement", "repo", "image_name")
            ):
                raise ValueError(f"Invalid SWE-Smith task at {path}:{number}")
            for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                tests = row.get(key)
                if (not isinstance(tests, list) or (key == "FAIL_TO_PASS" and not tests)
                        or not all(isinstance(test, str) and test for test in tests)):
                    raise ValueError(f"Invalid {key} at {path}:{number}")
            task_id = row["instance_id"]
            if task_id in examples:
                raise ValueError(f"Duplicate SWE-Smith instance_id at {path}:{number}")
            examples[task_id] = QueryExample(task_id, row["problem_statement"])
    if not examples:
        raise ValueError(f"No SWE-Smith tasks in {path}")
    return list(examples.values())


def _load_decrypted_examples(path: Path) -> list[QueryExample]:
    examples: list[QueryExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            examples.append(
                QueryExample(
                    query_id=str(record["query_id"]),
                    query=str(record["query"]),
                    answer=str(record["answer"]) if record.get("answer") is not None else None,
                )
            )
    return examples


def _load_query_tsv(path: Path) -> list[QueryExample]:
    if not path.exists():
        raise FileNotFoundError(f"Query TSV not found at {path}")
    examples: list[QueryExample] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"Malformed query TSV row: {row!r}")
            examples.append(QueryExample(query_id=row[0].strip(), query=row[1].strip()))
    return examples


def slice_examples(
    examples: list[QueryExample],
    *,
    offset: int,
    limit: int | None,
    shuffle: bool,
    seed: int,
) -> list[QueryExample]:
    sliced = list(examples)
    if shuffle:
        random.Random(seed).shuffle(sliced)
    if offset:
        sliced = sliced[offset:]
    if limit is not None:
        sliced = sliced[:limit]
    return sliced


def split_train_eval_examples(
    examples: list[QueryExample],
    *,
    train_limit: int | None,
    eval_limit: int,
) -> tuple[list[QueryExample], list[QueryExample]]:
    if train_limit is None:
        return list(examples), []
    train_examples = list(examples[:train_limit])
    eval_examples = list(examples[train_limit : train_limit + eval_limit])
    return train_examples, eval_examples
