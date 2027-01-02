# SWE-Smith training

[The training preset](../configs/train/swe_smith.yaml) uses the
[RECAP SWE-Smith environment](https://github.com/eth-medical-ai-lab/recap/tree/a7bd9c05d2c0f822427e11daf8347ad9f01980d4/agent_system/envs/swe_agent)
with this repository's offline vLLM collector and GRPO trainer. It uses the
same 300 tasks selected by RECAP from the [SWE-Smith training split](https://huggingface.co/datasets/SWE-bench/SWE-smith).
Each iteration samples 16 tasks and generates 8 independent solutions per task, for 128 rollouts total.
The preset uses the local Qwen3.5-9B checkpoint and four 80 GB A100s for
inference, cache scoring and training. These phases run in sequence.

## Prepare the tasks

From the project root in a Linux environment with the project's dependencies installed, run

```bash
uv sync --locked --inexact --extra swe-smith
source .venv/bin/activate
scripts/setup_swe_smith.sh
export PYTHONPATH="$PWD/artifacts/recap${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_swe_smith.py
```

The setup script checks out the pinned environment and data utilities under
`artifacts/recap` and downloads the selected training tasks. Keep that directory
on `PYTHONPATH` for collection and resume. The sparse checkout excludes RECAP's
own verl fork. The tests use simulated sandboxes and require no credentials.

The collector reads `artifacts/swe_smith/tasks/train.jsonl`. To use another selection,
set `dataset.swe_smith_path` to a JSONL file with unique `instance_id`, `repo`,
`image_name`, `problem_statement`, and arrays of test IDs named `FAIL_TO_PASS`
and `PASS_TO_PASS`. Only the issue text becomes the user message. The verifier
requires at least one failing test. The upstream `rollouts/train.jsonl` contains
repeated visits and is unused here.

## Choose a sandbox backend

For [remote Docker with optional gVisor](swe_docker.md), use the worker setup and
collector override in that guide and skip the E2B template step.

## Build E2B templates

Export `E2B_API_KEY` in the rollout environment. Building templates and running
sandboxes can incur E2B charges. The full selection uses 104 distinct images.
For a smaller trial, prepare templates from a smaller task file and point the
collector at the same file.

```bash
python artifacts/recap/scripts/swe_agent/train/build_e2b_templates.py \
  artifacts/swe_smith/tasks/train.jsonl --ledger artifacts/swe_smith/e2b_templates.json
```

The builder records progress in the ledger. Set `rollout.max_concurrent_episodes`
to fit the account's live sandbox limit. The default is eight.

## Four-GPU performance

During inference, one vLLM engine splits Qwen across GPUs 0–3. Each episode
can submit its next generation as soon as its own tool returns. A slow reset,
command or test suite no longer holds up the other episodes. Each slot stays
occupied through grading and cleanup. The collector writes completed results
with their original task and rollout indices. Sampling order and generated
solutions can change when GPU layout or scheduling changes.

Check the `streaming_collection_complete` log entry. Divide `generated_tokens`
by `elapsed_seconds` for collection throughput. `peak_inflight_requests`
counts simultaneous model requests. `sandbox_only_wait_seconds` measures
time waiting for sandboxes with no generation in flight. If that wait is high
and the worker or E2B account has capacity, try
`--set rollout.max_concurrent_episodes=16` and compare throughput and grader
timeouts. More slots can increase concurrent sandbox charges. This setting
leaves the number of tasks and attempts per task unchanged.

After vLLM exits, the four cache workers divide rescoring by the token counts
of intervals missing valid full-vocabulary probabilities. Grammar-constrained
summaries still require rescoring with the behavior checkpoint.

The GRPO actor uses four-way Ulysses sequence parallelism and keeps parameter
and optimizer shards on the GPUs. Each Qwen3.5 recurrent layer exchanges
projected tokens so each GPU runs a quarter of the heads over the whole
interval. The GPUs exchange the results back before the output projection.
Convolution and recurrent state reset at every interval boundary. Layers
reuse the validated boundaries within a single packed forward and its
checkpoint recomputation.

To check memory on a different machine, run the isolated capacity probe
with a fresh output path. It uses a synthetic fully trainable interval and
does not write a checkpoint.

```bash
python scripts/benchmark_actor_sequence.py --config configs/train/swe_smith.yaml \
  --length 65536 --repeats 3 --output artifacts/perf/swe-capacity.json
```

For a realistic comparison, replay cached training rows with the checkpoint
that collected them. Use complete groups of eight attempts. Both plain JSONL
and compressed JSONL with an `.xz` suffix work. Repeats update the in-memory
actor. Compare corresponding updates and report cold startup separately.

```bash
python scripts/benchmark_actor_sequence.py --config configs/train/swe_smith.yaml \
  --rollouts "$CACHED_ROWS" --checkpoint "$BEHAVIOR_CHECKPOINT" \
  --repeats 4 --output artifacts/perf/swe-replay.json
```

For less GPU memory, try `--set training.verl.fsdp.param_offload=true` and
`--set training.verl.fsdp.optimizer_offload=true`. Keep the per-rank token
budget at 16,384 for four ranks. To compare with the original recurrent
calculation, pass `--set training.verl.fsdp.shard_recurrent_heads=false`.
For the previous rollout schedule use `--set rollout.completion_driven=false`
with `--set 'rollout.gpu_ids=[0,1]' --set rollout.tensor_parallel_size=2`.

## Start training

Initialize the checkpoint pointer once in a fresh run directory. Substitute
your local checkpoint path as needed.

```bash
export RUN_ROOT="$PWD/artifacts/train/qwen-swe-smith-grpo"
export MODEL_PATH=/124090467/Qwen/Qwen3.5-9B
python - <<'PY'
import os
from pathlib import Path
from self_summarization_agent.checkpoints import write_latest_checkpoint

root = Path(os.environ["RUN_ROOT"])
model = Path(os.environ["MODEL_PATH"])
if (root / "latest").exists() or not (model / "config.json").is_file():
    raise SystemExit("Choose a fresh run root and a local model checkpoint")
write_latest_checkpoint(root, model)
PY
```

Run the following command for the first iteration and repeat it to resume.
Increase the iteration number for each subsequent update.

```bash
python -m self_summarization_agent.iteration_launcher \
  --config configs/train/swe_smith.yaml --latest-root "$RUN_ROOT" \
  --iteration 1 --resume --set "model.model_path=$MODEL_PATH"
```

For a single rollout with inline test scores, use

```bash
python -m self_summarization_agent.rollout_collection \
  --config configs/train/swe_smith.yaml --checkpoint "$MODEL_PATH" \
  --output artifacts/swe_smith/trial.jsonl --judge-inline \
  --set collection.train_task_count=1 --set training.group_size=1
```

## Rollout and grading

The limits follow [RECAP's SWE training config](https://github.com/eth-medical-ai-lab/recap/blob/a7bd9c05d2c0f822427e11daf8347ad9f01980d4/scripts/swe_agent/train/train.sh).

| Setting | Value |
| --- | ---: |
| Working context trigger after a tool round | 32,768 tokens |
| Model and training interval ceiling | 65,536 tokens |
| Action generation limit | 4,096 tokens |
| Summary generation limit | 8,192 tokens |
| Maximum successful compactions | 3 |
| Environment action limit | 200 |

Each sample gets a separate network-disabled sandbox. The policy calls one of
`bash`, `str_replace_editor`, or `finish()` per action. Files persist across
compactions. The runtime finalizes the full old token ledger before starting a
new interval with the same instructions, original issue, and wrapped summary.
It carries over no raw tool rounds. At the next threshold after three summaries
the runtime stops and grades the current patch.

SWE-Smith constrains vLLM to generate a single `<summary>...</summary>` block
so it cannot continue with tool calls after the closing tag. The decoder allows
literal `<` in the body before a space, a digit, or `=` for comparisons.
The runtime still accepts plain-text summaries. The collection profile includes
the decoding rule, so finish any pending iteration with the version that
collected its rollouts before switching versions.

The verifier applies the patch in a fresh sandbox and runs the failing tests
plus regression tests in the same files. A successful run earns 1 and a failed
run earns 0. The score applies to every interval in that sample. Malformed
actions or summaries terminate the rollout and still trigger verification.
The training mask excludes the failed generation. If patch capture exceeds
RECAP's size limit, only that rollout scores 0. Its verification records
`failure_reason="patch_too_large"`, an empty patch and zero tests run.
Infrastructure exceptions abort collection so the run can resume from completed rows.

The raw artifact stores the submitted patch and test counts under `verification`.
For rollout accuracy, average `verification.resolved` over all attempts,
including malformed and overlong attempts. The trainer's `mean_reward`
averages intervals, so a rollout that compacted can contribute multiple times
to that diagnostic.
The judging phase converts this result into training rewards on CPU. No retrieval
worker or language-model judge is needed. Use a new run root when changing task
files, prompts or compaction settings.
