"""Measure offline BrowseComp scheduling without judging or writing training data."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from self_summarization_agent.bcplus_backend import build_backend
from self_summarization_agent.config import (
    load_train_config, parse_cli_overrides, resolved_rollout_runtime, resolved_rollout_sampling_profile,
)
from self_summarization_agent.dataset import load_query_examples, split_train_eval_examples
from self_summarization_agent.iteration_launcher import _start_retrieval_worker, _stop_retrieval_worker
from self_summarization_agent.launcher_utils import build_runtime
from self_summarization_agent.merged_collect_step import _selected_split_examples
from self_summarization_agent.rollout_collection import _build_rollout_generator


def engine_metrics(generator):
    counters = Counter()
    for metric in generator.llm.get_metrics():
        name = metric.name.removeprefix("vllm:")
        if name in {"prefix_cache_queries", "prefix_cache_hits", "num_preemptions"}:
            counters[name] += metric.value
        if name == "time_to_first_token_seconds":
            counters["ttft_seconds"] += metric.sum
            counters["ttft_count"] += metric.count
    return counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "eval"], default="eval")
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--repeats", type=int, default=4, help="Includes the first cold run")
    args = parser.parse_args()
    cfg = load_train_config(args.config, parse_cli_overrides(args.overrides))
    if cfg.benchmark.name != "browsecomp" or not cfg.rollout.completion_driven or args.repeats < 1:
        parser.error("Use a completion-driven BrowseComp preset and positive repeats")
    checkpoint = (args.checkpoint or Path(cfg.model.model_path)).resolve(strict=True)
    examples = load_query_examples(cfg.experiment.bc_plus_root, cfg.dataset, require_answers=True,
                                   seed=cfg.experiment.seed)
    train, evaluation = split_train_eval_examples(examples, train_limit=cfg.dataset.train_limit,
                                                  eval_limit=cfg.dataset.eval_limit)
    selected = _selected_split_examples(cfg, split=args.split,
        examples=train if args.split == "train" else evaluation, sample_seed=None)
    size = cfg.training.group_size if args.split == "train" else cfg.evaluation.samples_per_task
    episodes = [(example.query_id, example.query) for example in selected for _ in range(size)]
    report = dict(config=args.config, overrides=args.overrides, checkpoint=str(checkpoint),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  versions={key: version(key) for key in ("torch", "transformers", "vllm")},
                  split=args.split, tasks=[example.query_id for example in selected], samples_per_task=size,
                  concurrency=cfg.rollout.max_concurrent_episodes, window_ms=cfg.rollout.completion_window_ms,
                  overlap=cfg.rollout.overlap_retrieval, runs=[],
                  sampling=resolved_rollout_sampling_profile(cfg, split=args.split))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output)
    with tempfile.TemporaryDirectory() as workspace:
        start = time.monotonic()
        process, url = _start_retrieval_worker(
            config_path=args.config, overrides=args.overrides, train_dir=Path(workspace),
            python_executable=sys.executable, gpu_ids=cfg.retrieval.gpu_ids,
            startup_timeout_seconds=cfg.retrieval.worker_startup_timeout_seconds,
        )
        try:
            backend = build_backend(cfg.experiment.bc_plus_root, cfg.retrieval, worker_url=url)
            report["retrieval_startup_seconds"] = time.monotonic() - start
            start = time.monotonic()
            generator = _build_rollout_generator(cfg, checkpoint, split=args.split, collect_engine_metrics=True)
            report["policy_startup_seconds"] = time.monotonic() - start
            for repeat in range(args.repeats):
                runtime = build_runtime(generator, backend, resolved_rollout_runtime(cfg, split=args.split))
                before = engine_metrics(generator)
                statuses = Counter()
                tokens = compactions = 0
                start = time.monotonic()
                for batch in runtime.run_many_stream(episodes, max_active_episodes=cfg.rollout.max_concurrent_episodes):
                    for _, result in batch:
                        statuses[result.status] += 1
                        tokens += result.token_usage["total_generated_tokens"]
                        compactions += len(result.summary_turns)
                seconds = time.monotonic() - start
                if sum(statuses.values()) != len(episodes):
                    raise RuntimeError("Incomplete rollout benchmark")
                after = engine_metrics(generator)
                after.subtract(before)
                row = dict(repeat=repeat, seconds=seconds, statuses=statuses, compactions=compactions,
                           tokens=tokens, tokens_per_second=tokens / seconds,
                           rollouts_per_hour=len(episodes) * 3600 / seconds, engine=after,
                           **runtime.collection_metrics)
                report["runs"].append(row)
                args.output.write_text(json.dumps(report, indent=2))
                print(json.dumps(row), flush=True)
        finally:
            _stop_retrieval_worker(process, url)


if __name__ == "__main__":
    main()
