# Faster inference and training for the self-summarization agent

Start with two experiments on the four A100 80 GB GPUs. **Overlap retrieval with rollout scheduling** for offline inference and **measure repeated Qwen recurrent work across GPU ranks** for actor training. Run both against a fresh baseline at `055348c`. For GRPO, prioritize collection. For hierarchical GAE, prioritize the actor. Keep each change independently reversible.

## What the recorded runs tell us

Median minutes over successful iterations 1–10, excluding value pretraining. The last column is the median of the paired phase sums. Timers inside training and collection overlap or nest, so their medians do not add up to the total.

| BrowseComp-Plus run | Merged collection | Training update | Combined |
| --- | ---: | ---: | ---: |
| Hierarchical GAE, four critic epochs | 38.4 | 54.7 | 93.4 |
| GRPO, stop at limit | 38.7 | 26.4 | 64.4 |

- **Hierarchical training** spent 41.3 minutes in the actor step and 10.6 minutes in the critic subprocess. A 10% reduction in actor time would save about four minutes per iteration at that workload.
- **Hierarchical collection** spent 27.4 minutes streaming 100 evaluation and 200 training rollouts, including 11.0 minutes inside tool handling. The engine can decode outstanding requests during this time. Measure the delay in receiving completions and submitting new requests before estimating any savings. Judge drain took 44 seconds.
- **Cache fallback** took 3.9 minutes for a median 179 of 200 training rows. In iteration 10, 170 rows contained 399 rescored intervals, all with grammar-masked generations. The other 169 intervals used rollout log probabilities. Median, p95 and maximum lengths were 18,719, 23,404 and 27,000 tokens across all 568 intervals.

Evidence comes from `phase_timings.jsonl` and `step_metrics.jsonl` in the local runs under `artifacts/train/{native-hierarchical-gae-stop-at-limit-critic-epochs-4,qwen-bcplus-native-grpo-stop-at-limit-format-recovery}/`. The collection breakdown uses the hierarchical run's `train-iterations-20261205T033519Z.log` and `rollouts/iteration-00010.jsonl`. These runs predate the latest parser, retrieval and training changes. They establish priorities only. The workloads differ, so the timing gap cannot be attributed solely to the estimator.

## 1. Establish a reproducible baseline

Use [hierarchical GAE](../../configs/train/native_hierarchical_gae_stop_at_limit_critic_epochs_4.yaml) and [GRPO](../../configs/train/native_grpo_stop_at_limit.yaml) as the initial production cases. Keep the checkpoint, task IDs, seeds, sampling profiles, tool limits, summary rules, judge, reward profile, optimizer schedule and device allocation fixed within each comparison. Use isolated output roots. Record the commit, resolved settings, package versions and GPU memory headroom.

| Benchmark | Procedure | Primary measures |
| --- | --- | --- |
| Interactive inference | Run one episode at a time with short, long and multi-compaction cases. Separate cold startup and warm requests. | End-to-end p50/p95 latency, time to first token from engine telemetry when available, decode tokens/s |
| Offline collection | Run the same task slice at production concurrency. Break out evaluation, training, tool calls, judge drain and cache fallback. | Completed rollouts/hour, generated tokens/s, request p95, active requests, prefix-cache hits, preemptions |
| Actor and critic | Replay identical validated cached rows, matching checkpoint and frozen advantages. Include mixed lengths, the longest legal interval and the final short minibatch. | Wall time per optimizer step, useful policy tokens/s, critic decisions/s, per-rank peak memory and idle time |
| Full iteration | Time evaluation through promotion of the next loadable checkpoint, including startup, export and teardown. | Minutes and GPU-hours per completed update, score and failure rates |

Extend [the actor probe](../../scripts/benchmark_actor_sequence.py) to select the actual preset and worker and replay real minibatches. Its synthetic single-sequence mode remains useful for memory tests. Add coarse timings to [the PPO loop](../../src/self_summarization_agent/verl_ray_trainer.py) for CPU batch construction, worker round trip and save. Trace a short warm window inside the worker to separate compute, collectives, host transfers and optimizer time. Avoid per-token synchronization. Compare a warm-up followed by at least three paired repeats and report the range alongside the median.

## 2. Keep inference requests moving

**First measure the queue.** [The completion loop](../../src/self_summarization_agent/runtime.py) calls `_execute_pending_tool_actions` synchronously. [The offline generator](../../src/self_summarization_agent/generation.py) coalesces finishes for 25 ms. Prefix caching, completion-driven collection, batched search, a persistent retrieval worker and judge overlap are already enabled. Record search batch size, search and document latency, ready-to-submit delay and how often decoding runs out of work while tools are outstanding.

1. Sweep the completion window at 0, 5 and 25 ms, then test 32, 50 and 64 active episodes at the best window. Keep single-episode latency separate. Stop increasing concurrency when memory pressure, preemptions or tail latency erase the throughput gain.
2. If tool waits stall admission, move retrieval I/O into a bounded queue. Keep the runtime as the sole writer of each ledger. Count tool-waiting episodes against the active limit. Associate results with episode, ledger version and call ID. Drain ready results between engine steps using a bounded polling interval, and wait on retrieval when no generation is outstanding.
3. Apply each episode's results in sampled call order before checking budgets or compaction. Preserve timeouts, skipped-call responses, cancellation and error propagation. Test delayed, reordered and duplicate replies, a slow search beside a fast episode, and shutdown with pending tools. Keep the synchronous path available for comparison.

## 3. Reduce actor work per update

[Qwen interval attention](../../src/self_summarization_agent/qwen_interval_attention.py) gathers positions and hidden states across sequence-parallel ranks. For an interval crossing a shard boundary, each participating rank runs the recurrent mixer from the interval start through its last local output. This preserves causal state and can repeat substantial work on long intervals.

1. Count mixer input tokens versus useful outputs per rank. Time position validation, hidden-state gathers, recurrent kernels, recomputation and backward communication. Compare four-way Ulysses with two-way Ulysses and two data replicas. Test one-way only if the longest valid sequence fits. Check the effective token budget, alignment padding and global loss denominator for each layout. GRPO's [zero-advantage shortcut](../../src/self_summarization_agent/zero_advantage.py) requires one data replica, so measure it separately.
2. If position processing is material, compute validated interval boundaries once per packed microbatch and supply them to each layer, including checkpoint recomputation. Keep metadata scoped to that microbatch. Preserve the differentiable hidden-state gather and summed cross-rank gradients. Verify recurrent and convolution resets at every interval and padding boundary.
3. If transfers dominate, disable parameter offload first, then test optimizer residency separately within measured memory limits. If batch construction dominates, reuse immutable CPU tensors across PPO epochs. Keep each optimizer minibatch, KL check and step in its original order. Retain sparse full-vocabulary projection and confirm its actual dispatch.

## 4. Optimize secondary costs in measured order

- **Critic.** In [the token trainer](../../src/self_summarization_agent/token_value_trainer.py) and [batch planner](../../src/self_summarization_agent/separate_value_trainer.py), measure padding, active replicas, collate time and peak memory per GPU. Compare the current 8,192-token budget with 12,288 and 16,384 under the same rollout minibatches. Keep oversized valid rows whole. Reuse prepared CPU tensors and batch transfers if profiling warrants it. Preserve both decision heads, frozen pre-fit targets, required predictions, rollout weights and critic-only states.
- **Cache.** [The scorer](../../src/self_summarization_agent/cache_scorer.py) projects selected positions but runs one interval per forward. First balance [worker waves](../../src/self_summarization_agent/merged_collect_step.py) by the exact lengths of cache misses alone. Then test small length-bucketed batches with independent causal rows and a bounded projection budget. Restore results by rollout and interval identity. Keep the single-row fallback for long inputs. Compare every reference log probability against the existing scorer. Grammar-masked scores always require full-vocabulary rescoring under the collection checkpoint.

## 5. Decide what to ship

- **Exact replay.** With fixed completions and tool outputs, require identical committed requests, raw completions, linked tools, IDs, masks, interval boundaries, cache provenance and terminal statuses. Exercise zero, one and multiple compactions, empty, malformed and over-limit summaries, forced answers, budget precedence, history rewrites and interrupted resume. Append only within an interval. Finalize the complete old interval before starting its successor with the unchanged system, original query and wrapped summary. A failed summary creates no successor. Never truncate or retokenize historical input.
- **Training parity.** Compare per-token log probabilities, advantages, loss, KL, clipping, gradients and a full optimizer step against the reference within tolerances established by repeated baseline runs. Require identical eligibility, rollout normalization, optimizer counts and failure masking. Include all-zero advantages, uneven shards and intervals crossing ranks. Start with the runtime, TITO, merged collection, cache, Qwen interval, sparse head, dual-clip PPO, zero-advantage and hierarchical value tests in [tests](../../tests/).
- **Performance and quality.** Advance a candidate when its gain exceeds run-to-run variation. Recheck the winner on complete paired iterations for both presets. Report generated lengths, task scores, malformed outputs, compactions, timeouts and p95 latency alongside throughput. Investigate any regression or apparent speedup from less work. Reject out-of-memory failures, evidence drift or a slower end-to-end run. Keep the previous defaults until the comparison passes.

## Running the implemented probes

All scheduling, batching and layout experiments are opt-in. Set `checkpoint` to the behavior checkpoint directory and `rows` to a matching cached training JSONL file. Start from the repository root with the training environment active. Choose fresh output paths for every invocation. Each probe runs independently of the training launcher and leaves published checkpoints untouched.

### Rollout scheduling

Run the reference first, then compare against the same split and checkpoint with retrieval overlap. For a window-only experiment leave overlap off and vary `rollout.completion_window_ms`. Use concurrency 1 for interactive latency. For throughput use at least as many episodes as active slots.

```bash
preset=configs/train/native_grpo_stop_at_limit.yaml
python scripts/benchmark_rollout.py --config "$preset" --output artifacts/perf/serial.json
python scripts/benchmark_rollout.py --config "$preset" --output artifacts/perf/overlap.json \
  --set rollout.completion_window_ms=5 --set rollout.overlap_retrieval=true
```

The probe uses the preset's model unless given `--checkpoint`. It measures one cold pass followed by three warm passes by default. Each pass repeats the task IDs with a continuing engine RNG and warm caches. Inspect generated tokens, terminal statuses and compactions alongside throughput. There is no judge in this probe. The production launcher remains the quality check. The engine counters report prefix-cache queries, hits and preemptions when available. Divide the time-to-first-token sum by its count when nonzero.

`rollout.overlap_retrieval` requires completion-driven offline generation. One retrieval worker services batches while the runtime handles other episodes. The episode limit bounds all outstanding searches, documents and generations together. `tool_only_wait_seconds` measures scheduler idle time with only tool work pending. `tool_io_seconds` includes work that overlaps decoding.

### Frozen-policy cache

Pass `--set rollout.balance_cache_misses=true` to the iteration launcher to weight cache-worker assignments by uncached interval lengths. Production rescoring always uses the original one-interval forward. The batched experiment changed reference log probabilities on real Qwen inputs and is confined to a read-only comparison. It writes timings and numerical errors only.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_cache.py --config "$preset" \
  --checkpoint "$checkpoint" --rollouts "$rows" --output artifacts/perf/cache.json
```

### Actor replay

Set `checkpoint` to the behavior checkpoint and `rows` to the matching cached training JSONL. A GRPO subset must contain complete query groups. For hierarchical GAE, use the hierarchical preset, the full matching batch and `--advantages` pointing to its fitted artifact alongside the frozen targets and critic manifest.

```bash
python scripts/benchmark_actor_sequence.py --config "$preset" --checkpoint "$checkpoint" \
  --rollouts "$rows" --repeats 4 --output artifacts/perf/actor-reference.json
python scripts/benchmark_actor_sequence.py --config "$preset" --checkpoint "$checkpoint" \
  --rollouts "$rows" --repeats 4 --output artifacts/perf/actor-layout.json \
  --set training.verl.fsdp.reuse_interval_boundaries=true
```

Each invocation starts from the behavior checkpoint. Repeats update the in-memory actor on the same rows with fixed behavior probabilities. Compare corresponding steps across processes. Exclude the first update from warm timings. Add `--trace-dir artifacts/perf/trace` in a separate run to export the second update per rank. Inspect `interval.positions`, `interval.hidden_gather`, `interval.recurrent_mixer`, NCCL and host copies. Profiled updates are marked in the report. The pinned verl resource pool reserves 10 CPU slots per rank, so a four-GPU local replay needs 40 Ray CPU slots.

### Hierarchical critic

```bash
python scripts/benchmark_separate_value.py \
  --config configs/train/native_hierarchical_gae_stop_at_limit_critic_epochs_4.yaml \
  --checkpoint "$checkpoint" --rollouts "$rows" --rollout-limit 32 \
  --decision-budgets 8192 12288 16384 --repeats 4 --output artifacts/perf/critic.json
```

The reference uses the preset unchanged. Variants enable `training.value.batch_decision_transfers` and use the listed per-replica token budgets. Each comparison reuses the reference's pre-fit targets. The report includes padding, active replicas, host collation and transfer submission time, GPU memory peaks, fitted prediction differences and a separate same-weight unbatched check.

## Pilot measurements on this checkout

**Keep the production defaults.** The most promising follow-up is a full-length four-GPU replay with GPU-resident actor parameters and optimizer state. The faster configuration below reduced median actor time by 46.8% on one small GRPO group. Longest-interval memory headroom, convergence and end-to-end quality still need validation.

The actor probes used Qwen3.5-9B in bf16 on four A100-SXM4-80GB GPUs. The cached fixture contained the four rollouts of query 1155 from iteration 1 of the four-epoch hierarchical run. They shared the initial behavior checkpoint and were replayed through the GRPO trainer. Their lengths were 9,792, 10,706, 13,504 and 15,942 tokens. Each replay update performed two optimizer steps with 13,008 eligible policy tokens across both epochs. The table excludes the first update and model startup. Other verification processes were running on the host, so treat these measurements as exploratory.

| Actor configuration | Warm seconds per update, median (range) | Interval layout builds per rank per update |
| --- | ---: | ---: |
| Four-way Ulysses, CPU offload, reference layout | 18.89 (16.46–18.96) | 96 |
| Two-way Ulysses, CPU offload, reused layout | 19.43 (19.26–20.21) | 2 |
| Four-way Ulysses, GPU resident, reused layout | 10.05 (10.04–10.43) | 2 |

To reproduce the third row, add the following overrides to the actor reference command with a fresh output path.

```bash
--set training.verl.fsdp.reuse_interval_boundaries=true \
--set training.verl.fsdp.param_offload=false \
--set training.verl.fsdp.optimizer_offload=false
```

Both residency and layout reuse changed together. The maximum absolute differences from the reference across four updates were 0.00090 for loss, 0.00033 for KL and 0.00131 for clip fraction. A separate 4,096-token synthetic comparison changed layout reuse alone. Warm medians were 4.91 and 4.69 seconds with overlapping ranges. The packed Qwen tests also compare gradients against independent interval execution.

**Critic.** One four-rollout, one-epoch pilot swept 8,192, 12,288 and 16,384 tokens per replica with combined transfers. Maximum prediction difference from the preset was 0.00000513. The middle budget split the batch into two forwards with two active replicas on average, despite lower padding. This small group had no post-compaction states. It provides limited evidence for selecting a production budget.

**Cache.** Across 7,273 sampled positions, batched projection had mean absolute log-probability error 0.00605 and maximum error 0.24722. The warm median also increased from 3.93 to 5.63 seconds. Keep this path confined to the probe. The production scorer remains unchanged.

**Inference.** A single live evaluation pass used the same four tasks in each process, 1,024 new tokens per request and zero allowed compactions. With the default 25 ms window and synchronous retrieval it took 21.44 seconds for 4,614 generated tokens. With a 5 ms window and overlap it took 19.23 seconds for 4,736 tokens. Both made 24 requests and reported zero preemptions. Neither run produced a scored answer. All four tasks in each run reached the context limit, and the generated sequences differed. These are scheduling smoke tests only. Both logs printed a native termination warning after the retrieval shutdown request. vLLM reported shutdown complete and all four GPUs were released.

The local timing reports are under `artifacts/perf/2026-12-26-pilot/`. They exclude raw prompts and sampled completions. The actor and critic probes did not publish checkpoints. No full paired production iterations or judged quality comparisons were run.
