# Self-Summarization Agent

This repo trains and evaluates a self-summarization research agent on BrowseComp-Plus and supports [SWE-Smith training](docs/swe_smith.md). The runtime preserves exact token IDs across each append-only interval.

Current scope:
- runtime loop with `search`, `get_document`, and `finish`
- SWE-Smith repository repair with isolated E2B sandboxes, a shell, a file editor, and patch verification
- runtime-controlled summarization after completed tool rounds
- interval-level RL trajectories that preserve reasoning, tool actions, tool results, and boundary completions
- BrowseComp-style run export
- smoke and unit-test entrypoints

Policy rollouts use vLLM, either in-process with `vllm_offline` or through a vLLM server with `openai_compatible`. Policy updates run on verl FSDP workers managed by Ray.

## Setup

Python requirement:
- `Python 3.12+`

Install dependencies with `uv`:

```powershell
uv sync --locked
```

The training presets load vLLM offline. The standalone run preset connects to a vLLM server that supports token-ID prompts and returns sampled token IDs.

If you prefer the project virtualenv directly:

```powershell
.venv\Scripts\Activate.ps1
```

## Repo Layout

- [main.py](/D:/M/CS/self-summarization-agent/main.py): CLI entrypoint for the smoke run
- [src/self_summarization_agent/runtime.py](/D:/M/CS/self-summarization-agent/src/self_summarization_agent/runtime.py): episode runtime and summarization logic
- [src/self_summarization_agent/trajectory.py](/D:/M/CS/self-summarization-agent/src/self_summarization_agent/trajectory.py): interval extraction, assistant-token masks, and training-cache validation
- [src/self_summarization_agent/train_grpo.py](/D:/M/CS/self-summarization-agent/src/self_summarization_agent/train_grpo.py): query grouping helper for RL samples
- [src/self_summarization_agent/export.py](/D:/M/CS/self-summarization-agent/src/self_summarization_agent/export.py): BrowseComp-style run export
- [tests](/D:/M/CS/self-summarization-agent/tests): unit and integration-style tests
- [bc-plus](/D:/M/CS/self-summarization-agent/bc-plus): benchmark checkout used as the eventual backend source

## What You Can Run Today

### 0. Real experiment launchers

These are the new primary entrypoints:

```powershell
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml
python -m self_summarization_agent.iteration_launcher --config configs/train/default.yaml --iteration 1 --latest-root /path/to/train-artifacts
```

Small CLI override layer:

```powershell
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml --limit 25 --retrieval-backend bm25
python -m self_summarization_agent.iteration_launcher --config configs/train/default.yaml --iteration 1 --set runtime.tool_budget=12
```

Sample configs live at:

- [configs/run/default.yaml](/D:/M/CS/self-summarization-agent/configs/run/default.yaml)
- [configs/train/default.yaml](/D:/M/CS/self-summarization-agent/configs/train/default.yaml)

### Reproducible BrowseComp train/eval splits

Set the same `dataset.split_seed` (default: `0`) and dataset sizes for every
method being compared:

```yaml
dataset:
  split_seed: 0
  train_limit: 730
  eval_limit: 100
```

When `train_limit` is set, the loader sorts unique query IDs, shuffles with a
local RNG seeded by `dataset.split_seed`, applies `offset`/`limit`, and takes
the train and eval ranges. The same questions, split seed, and size settings
produce the same ordered splits even if source-file order, experiment name,
method, `experiment.seed`, or `dataset.shuffle` differ. Duplicate query IDs are
rejected to prevent train/eval overlap. `dataset.shuffle` only controls ordinary
loading without a train/eval partition; it cannot disable seeded partitioning.

Use `--set dataset.split_seed=42` to select another partition. Experiment and
per-iteration sampling seeds still control training-task sampling within the
fixed training pool. Evaluation uses a fixed prefix of the eval pool, so also
keep `collection.eval_task_count` equal across comparisons.

This replaces the historical shuffle-dependent splits. Start new experiment
output directories for comparisons; do not mix the new partition with old
training/evaluation artifacts. Production collection lineage includes the split
seed and size settings and rejects resuming artifacts with an incompatible split.
Existing artifacts are not rewritten.

### 1. Smoke run

This is the quickest end-to-end check of the current runtime.

```powershell
uv run python main.py
```

What it does:
- uses a `FakeBackend`
- runs a scripted episode with `search -> get_document -> finish`
- exports the result in BrowseComp-style JSON

Expected output shape:

```json
{
  "query_id": "smoke-q1",
  "retrieved_docids": ["smoke-doc"],
  "result": [
    {
      "output": "smoke answer",
      "type": "output_text"
    }
  ],
  "status": "completed",
  "tool_call_counts": {
    "get_document": 1,
    "search": 1
  }
}
```

### 2. Run the test suite

For remote validation, run:

```powershell
uv run pytest -q
```

If you want to focus on the runtime path first:

```powershell
uv run pytest tests/test_runtime.py -q
```

Other useful subsets:

```powershell
uv run pytest tests/test_context.py -q
uv run pytest tests/test_rewards.py -q
uv run pytest tests/test_export.py -q
```

## Current Experiment Workflow

There are now two primary experiment launchers:

- `run_launcher` for benchmark execution and artifact export
- `iteration_launcher` for process-isolated vLLM rollout collection, judging, and clipped GRPO training updates

The runtime modules are still reusable directly if you want a custom server-side driver.

The practical workflow is:

1. Prepare local `bc-plus` assets:
   - decrypted dataset JSONL
   - retrieval indexes for `faiss` or `bm25`
2. Edit a config under `configs/run/` or `configs/train/`.
3. Launch a benchmark run with `python -m self_summarization_agent.run_launcher --config ...`.
4. Inspect:
   - per-query BrowseComp run files
   - `trajectories.jsonl`
   - `manifest.json`
5. Launch one process-isolated training iteration with `python -m self_summarization_agent.iteration_launcher --config ...`.
6. Inspect:
   - rollout JSONL under `artifacts/train/.../rollouts/`
   - `metrics.jsonl`
   - `eval_metrics.jsonl`
   - `accuracy_history.jsonl`
   - checkpoints

## Minimal Runtime Integration Pattern

The runtime is designed to be imported by a separate experiment or training driver.

```python
from self_summarization_agent.runtime import EpisodeRuntime
from self_summarization_agent.trajectory import extract_trainable_samples
from self_summarization_agent.train_grpo import group_samples_by_query

runtime = EpisodeRuntime(
    model=my_model,
    backend=my_backend,
    context_threshold_tokens=24000,
    max_context_tokens=32768,
)

result = runtime.run(query_id="q1", user_prompt="your benchmark question")
samples = extract_trainable_samples(result.trajectory_records, result.turn_rewards)
grouped = group_samples_by_query(samples)
```

What the runtime returns:
- `turn_records` as generation-level diagnostics for tool-call, summary, and final-answer steps
- `trajectory_records` as the actual RL samples, one per compaction/final-answer interval
- `turn_rewards` aligned with trajectory ids and shared across every interval in a rollout. By default, success earns 1 and failure earns 0, including unanswered BrowseComp format failures, budget exhaustion, and overlong rollouts. For terminal tasks a valid verifier score takes precedence over a format failure.
- `summary_turns`, `retrieved_docids`, and `tool_call_counts`

Each training interval begins with the same system instructions and the same original user request. After the first compaction, the latest compressed agent history is appended as a separate conditioning-only user message wrapped in `<summary>...</summary>`. On the OpenAI-compatible path, `search`, `get_document`, and `finish` are native function tools and tool results are linked `role: tool` messages. Summary boundaries are terminal runtime-control `user` messages, while forced-answer boundaries remain terminal runtime-control `system` messages; both are appended without changing the earlier interval prefix. API `tool_choice` disables tools for a summary or requires `finish` for a forced answer. The generated summary remains a normal assistant message and can contain either a `<summary>...</summary>` block or untagged summary text after thinking. The runtime stores the extracted summary for metrics and diagnostics, then rewraps that body when constructing the next interval after the unchanged task prefix. The runtime preserves the structured assistant reasoning, tool calls, tool-call IDs, and full raw sampled completion.

The default training preset enables `rollout.browsecomp_native_tools` for offline vLLM BrowseComp-Plus rollouts. Native mode renders the three function schemas once at each interval start, dispatches calls parsed from sampled IDs, and appends linked tool results. Summary and forced-answer generations use constrained decoding. Use a fresh output directory when changing formats because the collection profiles differ.

This context contract is trajectory schema version 3. Older rollout rows must be recollected under a fresh artifact root rather than resumed or mixed with schema-v3 data.

Every collection request asks vLLM to return its exact server-side prompt and completion token IDs. The runtime stores every request under `collection_tokens.generations`; at an interval boundary it also stores the final inference sequence as `collection_tokens.full_token_ids` plus an assistant-token mask. Earlier sampled completions must be exact subsequences of the final server-rendered prompt. Missing IDs or a mismatch terminates collection with an error; the cache step never substitutes locally retokenized text for these API trajectories. Cache v6 and training then use the stored IDs directly, including the exact first-generation prompt length used as the optional critic state anchor.

## How To Run Real Experiments

### Run launcher

Example:

```powershell
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml
```

Outputs:

- `runs/<experiment_name>/<query_id>.json`
- `runs/<experiment_name>/trajectories.jsonl`
- `runs/<experiment_name>/manifest.json`

Typical overrides:

```powershell
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml --limit 50
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml --retrieval-backend bm25
python -m self_summarization_agent.run_launcher --config configs/run/default.yaml --model-path /models/qwen
```

### Training rollout configuration

Training uses offline vLLM by default. To collect through a vLLM server, set `rollout.backend: openai_compatible` and `rollout.api_base_url`. BrowseComp presets with `rollout.browsecomp_native_tools: true` require offline vLLM.

- `rollout.api_model` must be the model name exposed by the server; when it is unset the resolved checkpoint path is sent as the model name
- `rollout.enable_prefix_caching` defaults to `true`; `vllm_offline` passes it directly to the owned vLLM engine
- the external server must already be serving the exact checkpoint selected by the launcher, with Qwen3.5 reasoning, native tool parsing, and `--enable-prefix-caching`; prefix caching is an engine-startup option and cannot be enabled by a Chat Completions request, while restarting or hot-swapping that server at an iteration boundary remains an external orchestration responsibility
- each iteration evaluates the selected checkpoint, collects its training trajectories, caches the exact collected token sequences plus reference logprobs, runs clipped GRPO updates, writes the next vLLM-loadable checkpoint, then advances the `latest` checkpoint pointer

For server-based collection, verify the server with the included compatibility probe:

```powershell
uv run python scripts/probe_openai_compatible_runtime.py --base-url http://127.0.0.1:8000/v1 --model /path/to/checkpoint --tokenizer /path/to/checkpoint
```

The probe makes a forced native `finish` call and fails unless the response contains one structured tool call plus exact `prompt_token_ids` and completion `token_ids`. The client automatically sends `extra_body.return_token_ids: true` and `chat_template_kwargs.enable_thinking`.

### Process-isolated rollout/training loop

The new orchestration path uses checkpoint files as the weight-sync boundary:

```powershell
python -m self_summarization_agent.rollout_collection --config configs/train/default.yaml --checkpoint /path/to/checkpoint --output /path/to/rollouts.raw.jsonl --judged-output /path/to/rollouts.judged.jsonl
python -m self_summarization_agent.rollout_collection --config configs/train/default.yaml --checkpoint /path/to/checkpoint --output /path/to/rollouts.raw.jsonl --judged-output /path/to/rollouts.judged.jsonl --resume
python -m self_summarization_agent.judge_step --config configs/train/default.yaml --checkpoint /path/to/checkpoint --rollouts /path/to/raw-rollouts.jsonl --output /path/to/judged-rollouts.jsonl
python -m self_summarization_agent.cache_step --config configs/train/default.yaml --checkpoint /path/to/checkpoint --rollouts /path/to/judged-rollouts.jsonl --output /path/to/cached-rollouts.jsonl --resume
python -m self_summarization_agent.train_step --config configs/train/default.yaml --checkpoint /path/to/checkpoint --rollouts /path/to/cached-rollouts.jsonl --output-checkpoint /path/to/next-checkpoint
python -m self_summarization_agent.iteration_launcher --config configs/train/default.yaml --iteration 1 --latest-root /path/to/train-artifacts --resume
```

#### Artifact storage

The iteration launcher and critic warmup write new raw, judged, cached and
evaluation rollouts as `*.jsonl.xz` by default. Each appended row is a separate
lossless XZ stream. Decompression returns ordinary UTF-8 JSON Lines with the
full trajectory, sampled token IDs, masks and logprobs. Read a file with
`xz -dc FILE.jsonl.xz` or the project's `jsonl_io.open_jsonl`. Metrics stay plain.

Use `--set collection.compress_rollouts=false` for new plain JSONL files.
Resume keeps the existing format of each file and rejects ambiguous paths
where both formats exist. Standalone collection, judging and caching commands
use the requested filename, so give outputs a `.jsonl.xz` suffix to compress them.

If a completed critic warmup references a plain `.jsonl` file that has since
been compressed, the loader checks the decompressed bytes of its `.jsonl.xz`
replacement against the original SHA-256 digest. Keep the original manifest
and preserve every byte, including whitespace, when migrating such files.

Checkpoint export hard-links each file in verl's `huggingface/` directory to
the vLLM checkpoint root when the filesystem supports it. Both names share
the same data, so treat published files as immutable. Filesystems without
hard links use copies. Separate critic and optimizer state retain their
original formats.

For the intended GPU run:

- each iteration's eval-then-train collection uses one collection-scoped FAISS worker; it is shut down and joined together with the policy collection boundary before judging begins
- eval and training policy engines run in isolated subprocesses with their corresponding sampling profiles; process exit is the authoritative vLLM teardown boundary
- `rollout.max_concurrent_episodes` bounds active episodes. With offline vLLM, `rollout.completion_driven: true` advances each episode when its generation finishes. Nearby tool requests share a retrieval batch. The collection log reports wait time, tool time, generated tokens, and request latency.
- exact `vllm_offline` training generations retain raw sampled-token logprobs and assemble v6 training caches directly from authoritative collection IDs and assistant masks before the policy process exits
- after both raw artifacts are complete and policy/retrieval teardown is confirmed, one judge vLLM loads on GPUs 0-3 with tensor parallel size 4 and judges all pending eval rows followed by all pending training rows
- `rollout.overlap_judge: true` instead overlaps merged collection with judging: the collection-scoped retrieval worker starts first, the judge engine loads before the policy children and sizes its GPU budget around the resident retrieval footprint, streamed raw rows are judged as they complete, and the post-collection judge phase only catches rows the stream missed; this requires the judge and policy engines to fit in GPU memory simultaneously (disjoint `judge.gpu_ids`/`rollout.gpu_ids` or reduced `judge.gpu_memory_utilization`) and falls back to sequential judging if the judge worker fails to start
- `rollout.extra_sampling_params` supplies backend sampling options for training and evaluation; `evaluation.extra_sampling_params` overrides individual options for checkpoint evaluation, whose generator is constructed from the resolved evaluation profile instead of mutating the training generator
- raw and judged rollout rows record the resolved sampling profile and its SHA-256 ID; eval metrics copy that identity, and resume rejects eval artifacts produced by a different profile
- `judge_step` remains the resume/fallback path when only raw rollout artifacts exist; it can use a different judge model from `judge.model_path` and writes judged rollouts with `turn_rewards`
- Merged collection reuses valid full-vocabulary rollout caches. After judge teardown, `rollout.cache_gpu_ids` selects GPUs for rescoring the remaining exact intervals. Each GPU loads one independent copy of the collection checkpoint. The default is `[0]`. Resume validates completed cache rows before processing the remainder.
- interrupted iterations can be resumed with `--resume`; the launcher skips completed collection, judge, cache, training, and eval phases based on artifact validation, and `--resume-rollouts` remains a deprecated alias
- training checkpoints are written through `.iteration-NNNNN.incomplete`; a complete staged checkpoint is promoted on resume, while an incomplete one is retained as `.stale-NNN` before the update is retried
- training loads the same checkpoint on GPUs 0-3 through the distributed long-context backend
- training consumes cached rollout JSONL and applies `training.update_epochs` clipped GRPO passes over every assistant-token span in each interval using token-level reference logprobs
- iteration `N` evaluates checkpoint `N-1` before collecting the training batch for update `N`; eval artifacts and `eval_metrics.jsonl` retain the evaluated checkpoint's `N-1` label
- after the last requested update, run `iteration_launcher --iteration N --eval-only --resume` to evaluate final checkpoint `N`, because there is no following training iteration to evaluate it
- the launcher advances `latest` only after the next checkpoint is complete and vLLM-loadable

The default BrowseComp-Plus configuration uses Qwen3.5 thinking-mode sampling
with temperature 1.0, presence penalty 1.5, top-p 0.95, top-k 20, min-p 0.0,
and repetition penalty 1.0. These settings affect generation. Training uses
raw policy logprobs.

The default BrowseComp-Plus preset checks the 16,000-token threshold after each
tool round. It allows four successful compactions and ends the rollout with
reward 0 if another tool round reaches the threshold. The compaction limit
disables the episode budgets that trigger forced answers.

Initialize a fresh run's `latest` pointer to the starting policy with
`write_latest_checkpoint`, then run the default preset with the wrapper.

```bash
scripts/train_iterations.sh --iterations 1 \
  --latest-root artifacts/train/qwen-bcplus-native-compaction-train
```

The `scripts/train_iterations.sh` wrapper reads the config with all `--set`
overrides and automatically enables value pretraining for a separate critic
(GAE or MC). Before entering its iteration loop, it runs a resumable
`iteration_launcher --iteration 0 --pretrain-only --auto-value-pretraining`
startup stage. Warmup finishes before checkpoint-zero evaluation or any online
rollouts; non-value and historical shared-head configs skip this initialization.
Completed warmup is reused, advanced actor/critic pairs keep their existing
critic, and startup failures stop the script before the loop. The same effective
pretraining settings are forwarded to every iteration. For a cold-critic control,
pass `--set training.value_pretraining.enabled=false` explicitly. Direct
`iteration_launcher` calls continue to honor the configured enabled flag unless
`--auto-value-pretraining` is supplied.

### Segment GAE with a categorical critic

[`configs/train/compact_separate_gae_ppo.yaml`](configs/train/compact_separate_gae_ppo.yaml)
uses the separate critic with 51 evenly spaced value bins on `[0, 1]`,
`gae_lambda: 0.95`, and undiscounted returns (`gamma = 1`). Each segment is one
existing compaction interval. Its value is the probability-weighted mean of the
bin supports, evaluated at the exact first-generation prompt boundary.

Each iteration first evaluates the carried critic, then freezes segment GAE
advantages and targets `y = V_old + A` in `frozen_value_targets.json`. Critic
training uses cross-entropy with the nearest value bin as the class label.
A target halfway between two bins rounds to the higher bin. The actor uses
the original frozen advantages for every PPO epoch. Fitted predictions are diagnostics and supply
the next iteration's critic. No reward KL or step costs are added.

Successful compaction bootstraps from the successor's wrapped-summary prefix;
actual termination has zero bootstrap. The final reward is counted once in the
return recurrence while every original interval retains its judged reward.
Missing interval links fail closed. Exact IDs, raw completions, masks, and
runtime transitions are unchanged. Critic loss keeps equal total rollout weight.

The new artifact and checkpoint manifests distinguish the source critic from
the updated critic and bind the frozen targets to the ordered collection.
Retries restart fitting from the committed input critic and reuse verified
frozen targets. Start a fresh experiment when changing head support, baseline
timing, or estimator; ordinary resume rejects incompatible method changes.
Value checkpoints record their reward support. Start a fresh value run when
switching from a signed-reward checkpoint. Existing judged token caches can be
reused. Training reads historical failure labels of `-1` as `0`.

For a matched comparison with native-tool GRPO, initialize both runs from the
same starting policy. Use a fresh GAE artifact directory and disable the
wrapper's critic warmup so GAE uses the same rollout budget as the baseline.

```bash
scripts/train_iterations.sh --iterations 1 \
  --latest-root artifacts/train/qwen-bcplus-native-compact-separate-gae-ppo \
  --config configs/train/compact_separate_gae_ppo.yaml \
  --set training.value_pretraining.enabled=false
```

For matched controls, set `training.value.num_bins=2` on the GAE preset, or also
set `training.advantage_estimator=compaction_mc_value` to use pre-fit MC.
`gae_lambda=1` recovers the pre-fit MC targets. The historical separate-MC
preset below retains post-fit advantages. Evaluate task success and held-out
value MSE/Brier/log loss; `target_ce` is encoding-dependent and should not be
compared directly across bin counts. Bin spread is not calibrated model uncertainty.

### Pretrain the segment critic on 200 traces

The [`compact_separate_gae_ppo_pretrained.yaml`](configs/train/compact_separate_gae_ppo_pretrained.yaml)
preset explicitly configures the critic-only stage before the first normal
GAE / dual-clip PPO iteration. The wrapper also enables this stage automatically
for the original separate GAE and MC presets. Use a fresh run root initialized
with the same base actor as the control, then launch:

```bash
scripts/train_iterations.sh --iterations 10 \
  --latest-root /path/to/separate-gae-pretrained-run \
  --config configs/train/compact_separate_gae_ppo_pretrained.yaml
```

Warmup collects exactly 50 training questions with four attempts each. The 200
traces include failures; 40 questions (up to 160 eligible traces) fit the critic and 10 questions
(up to 40 eligible traces) select its checkpoint. Both splits include format failures with valid token evidence. Warmup requests no extra evaluation rollouts and
preserves the existing 730/100 benchmark partition. The 10-question holdout is
temporary warmup validation; its fixed-policy labels are not used to select
checkpoints once the actor changes. A small number of positive outcomes limits
how precisely this holdout can assess value quality.

All critic backbone and head parameters train together from the first minibatch,
with terminal MC rewards on every eligible interval and equal total weight per
rollout. Warmup uses backbone/head learning rates `1e-5`/`1e-4`, up to 20 full
epochs, validation every epoch, and patience five. The best rollout-weighted
validation Brier selects the export; ties retain the earlier checkpoint. Epoch
zero remains a fallback if training never improves validation. Metrics also
compare the selected critic with the fitting-set success-rate constant.

To avoid collection, supply an existing judged, exact-token cached batch from
the same starting actor and sampling profile:

```bash
scripts/train_iterations.sh --iterations 10 \
  --latest-root /path/to/separate-gae-pretrained-run \
  --config configs/train/compact_separate_gae_ppo_pretrained.yaml \
  --set training.value_pretraining.reuse_rollouts_path=/absolute/path/to/base-policy.cached.jsonl
```

Reuse validates the complete 50-by-four batch, training-question membership,
rewards, lineage, and exact token evidence. It does not truncate larger batches
or replace failures. Invalid records keep their existing exclusion rules and
eligible counts are reported without collecting replacements.

Artifacts live under `<run>/value_pretraining/`. `dataset_manifest.json` binds
the immutable source and question split; `metrics.jsonl` records epoch metrics;
`best/` and `last/` point to private epoch checkpoints. Only the selected and
latest committed checkpoints are retained. Optimizer and RNG state resume at
epoch boundaries with `--resume`; mismatched inputs require a fresh output root.
The completion marker is written after the selected checkpoint and manifest.
Warmup collection/fitting costs are reported separately in the manifest and
included in the launcher's phase timings.

The first online update loads only the selected critic weights, resets Adam,
and uses the existing online learning rates and fitting epochs. It independently
collects a new batch, freezes pre-fit GAE values/advantages, fits the critic, then
runs dual-clip PPO. Automatic startup requires `vllm_offline`: a distinct engine
seed is recorded for this first online training batch, without pinning every
request to the same seed. Later actor/critic pairs resume their own critic and
optimizer and skip warmup. Historical presets keep their configured default
when invoked directly; the training wrapper enables warmup for separate critics
unless explicitly disabled with `--set`.

The standalone entry point supports inspecting or preparing an initializer
without launching policy training:

```bash
.venv/bin/python -m self_summarization_agent.value_pretraining_step \
  --config configs/train/compact_separate_gae_ppo_pretrained.yaml \
  --checkpoint /absolute/path/to/base-actor \
  --output /absolute/path/to/value_pretraining
```

### Separate MC critic with PPO updates

[`configs/train/compact_separate_mc_ppo.yaml`](configs/train/compact_separate_mc_ppo.yaml)
keeps the Qwen3.5-9B actor and initializes a separate Qwen3.5-0.8B critic from
`/124090467/Qwen/Qwen3.5-0.8B`. The critic trains its text backbone and a
zero-initialized two-class linear head at exact interval-start prefixes.

Each iteration fits the critic on all current trajectories for
`training.value.fitting_epochs`, using the final binary rollout outcome as the
MC cross-entropy label. Loss is averaged over intervals within each rollout,
then over rollouts. After fitting, the same trajectories receive fixed
`R - V_fitted` advantages, broadcast over every assistant token. The actor runs
`training.update_epochs` clipped PPO passes with the original cached behavior
log probabilities. There is no cross-fitting, GAE, bootstrapping, group-relative
normalization, or shared actor/value gradient. The critic subprocess exits
before actor workers allocate GPUs.

Use a fresh artifact root with its `latest` pointer initialized to the chosen
base actor, then use the existing iteration launcher:

```bash
scripts/train_iterations.sh --iterations 10 \
  --latest-root /path/to/separate-mc-run \
  --config configs/train/compact_separate_mc_ppo.yaml
```

The preset starts with 3 critic epochs (backbone LR `1e-5`, head LR `1e-5`)
and 2 actor epochs (LR `1e-6`, clip range `0.2`). Critic minibatches are measured
in rollouts (`rollout_minibatch_size`); `prefix_microbatch_size` controls prefix
memory use. `training.value.gpu_id` selects the critic subprocess's GPU.
`training.target_kl` stops further actor minibatches after the measured
behavior-policy KL exceeds the threshold. `training.value.loss_coefficient`
is for the older shared-head mode and is not used by the separate critic.
These settings are pilot defaults, not evidence of better task performance.

The separate critic performance preset uses 8 training prefixes and up to 32
evaluation prefixes per microbatch, length bucketing, and an 8192 padded-token
budget (`max_prefix_tokens_per_batch`). A valid prefix above this batching budget
runs alone; it is never truncated. `eval_prefix_microbatch_size: null` inherits
the training microbatch size. Batching preserves the global rollout minibatch
and each interval's rollout-normalized weight. These batch sizes should be tuned
against available memory and the actual prefix-length distribution.

`training.value.activation_checkpointing` controls only the critic (the preset
disables it); `null` inherits the actor's setting. The default fit path skips
pre-fit and intermediate full evaluations, then computes all final fitted values
exactly once for PPO advantages. Set `eval_before_fit: true` and
`eval_every_n_epochs: 1` to restore intermediate diagnostics. The epoch `online_bce`
metric averages losses observed during training; it is not frozen-model validation.

`evalset_interval: 5` scores the matching behavior-policy evaluation collection
every fifth output iteration. `diagnostics_interval: 5` enables calibration bins
and state-stratified training diagnostics on that cadence. Each accepts `0` to
disable optional work and `1` for every update; custom non-iteration checkpoint
names are skipped unless the interval is `1`. Neither setting skips final training
predictions. Unscheduled measurements have explicit skip markers, not stale values.
Progress updates are throttled by `progress_interval_seconds`, with phase boundaries
always reported. Basic final value/advantage metrics and integrity checks remain enabled.

Metrics include model/sample loading, epoch training, final prediction throughput
and padding, diagnostic evaluation, saving, and advantage preparation. The
`critic_phase_timings.json` sidecar records actual advantage export and total phase
time without rewriting the advantage artifact; the parent adds subprocess wall time.
Kernel diagnostics report which Qwen linear-attention kernels are available.
`flash-attn` alone does not provide the separate FLA and causal-conv1d kernels.

For an isolated comparison on saved data, run the following only on an idle GPU.
It reads the checkpoint, fits in memory, and writes a new benchmark JSON without
modifying the checkpoint or input trajectories:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/benchmark_separate_value.py \
  --config configs/train/compact_separate_mc_ppo.yaml \
  --checkpoint /path/to/checkpoints/iteration-00003 \
  --rollouts /path/to/rollouts/iteration-00004.jsonl \
  --output /path/to/new-benchmark.json --rollout-limit 8 --repeats 2
```

The benchmark compares the previous evaluation/batching/checkpointing settings
against the configured settings, using the same global rollout batches and epochs.
It reports model-load/fit time and final-value differences; checkpoint saving and
evaluation-collection scoring are outside its scope. `--fitting-epochs 1` is an
optional benchmark-only override for a short smoke run.

Actor files stay at the checkpoint root for vLLM. The `critic/` directory stores
the critic model, head, tokenizer metadata, AdamW state, and update count.
`training_manifest.json` identifies the paired checkpoint, and
`fitted_advantages.json` records immutable update inputs and provenance.
Publication requires both models. Resume requires the saved critic; it never
silently reinitializes it. An incomplete update restarts from the prior
committed pair. Critic optimizer state persists across iterations; the actor
retains the existing per-iteration optimizer reset behavior.

The verl FSDP actor consumes exact token caches and never truncates or
retokenizes interval histories. The existing read-only `evaluate_value` command
also supports paired separate-critic checkpoints and loads only the small
critic. Same-collection critic metrics remain labeled as training metrics.

### Value for compaction experiment

Compare the compact value MC run with the default GRPO run (requires `matplotlib`):

```bash
python scripts/plot_compact_value_mc_comparison.py
```

This reads `artifacts/train/{qwen-bcplus-train,qwen-bcplus-compact-value-mc}/eval_metrics.jsonl`
and writes a PNG/SVG dashboard, standalone accuracy SVG, matched-checkpoint CSV,
and text summary under `artifacts/train/compact_value_mc_comparison/`. The dashboard
compares accuracy, accuracy differences, malformed-output rate, budget and generated
tokens, correct answers per 1,000 budget tokens, summary frequency/size, and search
usage. The summary reports latest, best, and last-five-checkpoint accuracy; these
are descriptive comparisons of the two runs, not independent statistical trials.
Missing optional metrics remain gaps. Use `--artifacts-dir`, `--default-run`,
`--mc-run`, `--output-dir`, or `--last-n` to customize inputs and output.

[`configs/train/compact_value_mc.yaml`](configs/train/compact_value_mc.yaml) enables the Monte Carlo actor-critic experiment. At the start of each interval, the shared language-model backbone feeds a zero-initialized two-class value head from the hidden state at the exact end of the first collected generation prompt. Before any update, the trainer freezes `V_old` for the whole batch and uses `R - V_old` as every generated token's interval advantage. Critic cross-entropy is averaged within each rollout before averaging across rollouts, so extra compactions do not give a rollout extra critic weight.

The verl FSDP worker evaluates frozen `V_old` through the exact state anchor and uses verl’s packed remove-padding/Ulysses path for policy log probabilities. The value-specific changes are gated by `training.value.enabled`; ordinary group-relative GRPO keeps its existing loss path.

The policy remains a normal Hugging Face checkpoint for vLLM. The value head is saved in a `compaction_value/` sidecar subdirectory as `compaction_value/compaction_value_head.safetensors` plus `compaction_value/compaction_value_config.json`; value-enabled resumes after iteration zero require both policy and sidecar state. The preset uses `training.backend: verl_ray` with `training.verl.worker_backend: verl_fsdp`. A repository-owned verl actor adds the shared-backbone value loss while the four FSDP/Ulysses ranks keep the exported policy namespace unchanged. Frozen values are evaluated from exact causal prefixes, and alignment padding is explicitly zero-weighted instead of dropping intervals. `runtime.train_update_timeout_seconds` can give this update a separate wall-clock limit without weakening collection and judge timeouts; progress is written atomically to `iteration-NNNNN.train-progress.json`.

#### Joint loss with a separate value-head learning rate

[`configs/train/compact_value_mc_head_lr.yaml`](configs/train/compact_value_mc_head_lr.yaml) changes only the run identity/output directory and sets `training.value.head_learning_rate: 1.0e-4`. The backbone keeps `training.learning_rate: 1.0e-6`. The objective remains `L_policy + loss_coefficient * L_value`: critic gradients still reach the backbone, both optimizer groups step together, and old actor advantages remain frozen. Omitting the head LR (or setting it to null) keeps the historical shared parameter group. An explicit head LR equal to the actor LR is the compatibility control. Compare `1e-5` and `1e-4` while keeping the coefficient, batching, epochs, splits, and seed set matched; use the existing `--set training.value.head_learning_rate=1.0e-5` override when launching an experiment.

For R rollouts with m_r eligible states each, the value loss uses `w_(r,j) = 1 / (R * m_r)`. One single-interval rollout and one three-interval rollout therefore receive weights `[1/2, 1/6, 1/6, 1/6]`. Weights are computed before batching/padding, and padding contributes zero. Each minibatch retains its collection-weighted contribution; this experiment does not rescale value gradients by minibatch count or normalize each minibatch independently.

The verl integration extends its existing LambdaLR to include the new group, preserving scheduler progress and the head/backbone LR ratio. Unsupported scheduler types fail explicitly. Head weights retain the existing checkpoint sidecar format. **This change does not add optimizer-state persistence across collection iterations**; Adam moments follow the existing reset lifecycle in every comparison arm.

Metrics include actual `value/backbone_learning_rate`, `value/head_learning_rate`, and their ratio. `value/eval_loss_before` and `value/eval_loss_after` are frozen, rollout-weighted BCE on the training collection. `value/eval_before/*` and `value/eval_after/*` also report Brier score, explained variance (null for constant targets), value distribution summaries, and weighted calibration bins/error. Initial/post-compaction breakdowns use explicit interval metadata; legacy records without it are labeled unknown. Each breakdown recomputes equal rollout weights within its own subset. Historical `value/loss` and contribution metrics remain available but are not held-out validation losses.

For LR selection, reserve a fixed critic diagnostic set by query before any training, separate from both all training queries and the final policy holdout. Prepare exact-token, judged, cached records with the existing collection/cache workflow. Evaluate these same records without updating weights:

```bash
python -m self_summarization_agent.evaluate_value \
  --config configs/train/compact_value_mc_head_lr.yaml \
  --checkpoint /path/to/checkpoint \
  --rollouts /path/to/fixed-critic-records.cached.jsonl \
  --generating-checkpoint-id iteration-00000 \
  --training-query-ids /path/to/all-training-query-ids.json \
  --policy-eval-query-ids /path/to/final-policy-eval-query-ids.json \
  --output /path/to/critic-diagnostics.json
```

Both query manifests are JSON arrays of string IDs and must cover the full intended splits, not just one collection batch. The evaluator rejects overlap and missing exact token evidence, records the generating policy separately from the evaluated checkpoint, and never calls an optimizer update or saves weights. Fixed outcome labels belong to the generating policy, so account for their staleness when evaluating later checkpoints. Compare against a constant predictor estimated from training outcomes; keep final policy evaluation separate.

### Qwen3.5 recurrent interval isolation

All repository-owned verl FSDP actors (GRPO, shared value, and separate value) install
`qwen_interval_attention.py` before FSDP wrapping. Qwen3.5's recurrent layers
require interval boundaries in addition to the position resets already handled
by full attention. The adapter gathers recurrent inputs across Ulysses shards,
runs the native convolution and recurrence separately for each complete interval,
and returns the local output slice. Its autograd gather sums cross-rank input
gradients; FSDP retains responsibility for parameter-gradient averaging. This
also applies during activation-checkpoint recomputation.

Keep the current packing and Ulysses configuration: the adapter fixes both
cross-interval state leakage and missing state at shard boundaries. It leaves
collected token IDs, masks, cached probabilities, model parameters, and checkpoint
namespaces unchanged. Full attention and feed-forward layers remain sequence
parallel; recurrent computation may be repeated on ranks that share an interval,
so its memory and runtime costs are higher than the incorrect shard-local path.
This adapter supports the text-only, cache-free training path and rejects
ambiguous packed position metadata.

### Policy training with verl FSDP

See the [inference and training performance guide](docs/plans/2026-12-26-inference-training-performance.md#running-the-implemented-probes) for rollout scheduling, cache batching, actor replay and hierarchical critic benchmarks. The experiments are opt-in.

The iteration launcher uses `training.backend: verl_ray` and `training.verl.worker_backend: verl_fsdp`. The driver packs cached intervals into verl batches, dispatches them to the FSDP worker group, and exports the updated policy as a vLLM-loadable checkpoint. When updating an older training YAML, remove any `model.backend: transformers` line so the model inherits the vLLM default.

Example override:

```powershell
python -m self_summarization_agent.iteration_launcher --config configs/train/default.yaml --iteration 1 --latest-root /path/to/train-artifacts --set training.backend=verl_ray --set training.verl.worker_backend=verl_fsdp --set training.verl.num_gpus_per_worker=4
```

Useful `training.verl` knobs:

- `address`: connect to an existing Ray cluster; leave unset for local Ray initialization inside the remote training job.
- `num_gpus_per_worker`: GPU resources requested by the training actor; defaults to `len(training.gpu_ids)` or `training.data_parallel_size`.
- `fsdp`: native verl/FSDP knobs such as `strategy`, per-GPU microbatch/token limits, remove-padding, torch compile, Ulysses sequence parallelism, and CPU offload.
- `shutdown_ray`: shuts down Ray after checkpoint save when the train step owns Ray initialization.

## Notes

- The summarization trigger is runtime-controlled, not model-controlled.
- Summarization happens only after a completed tool round.
- `runtime.generated_token_budget` limits `budget_consumed_tokens`: all model completion tokens, including thinking, actions, summaries, and forced answers, plus each raw appended tool result counted once. `total_generated_tokens` remains model-output-only for reporting. Budget exhaustion takes priority over compaction.
- Set `runtime.max_compactions` to a nonnegative integer (for example, `--set runtime.max_compactions=2`) to disable tool and generated-token budgets and their forced answers. After that many successful compactions, reaching `runtime.context_threshold_tokens` after a tool round ends the rollout as `overlong` with reward 0 on every interval by default. Add `--set runtime.force_answer_at_compaction_limit=true` to request one final answer at that boundary and judge it normally. With `max_compactions=0`, this boundary applies to the initial interval.
- During training, the BrowseComp voluntary-stopping presets give a correct voluntary answer 1, a correct cap-forced answer 0.9, and a wrong answer 0. During evaluation, only a correct voluntary answer earns credit. Reaching the context threshold after the last allowed compaction ends an unanswered evaluation rollout as `overlong` with reward 0. GRPO and interval value training use the rollout label for earlier actions, but the entire forced completion (including reasoning) has no policy loss. Voluntary answers remain trainable. The default binary reward profile does not mask forced answers.
- Compaction and forced-answer instructions are appended to the current interval; they never replace or reconstruct its preceding context.
- `model.chat_template_path` selects the agent chat template. The bundled Qwen3.5 template formats the initial system and user messages, including tool definitions and any carried summary. During the interval, the runtime appends generated tokens, tool results, and controls to the token ledger.
- A successful compaction starts a fresh interval with the unchanged system instructions, unchanged original user request, and the latest `<summary>...</summary>`-wrapped compressed agent history; no raw assistant/tool tail is retained.
- RL training data is produced as one sparse-masked sample per interval: action, tool-call, summary, and final-answer tokens are trainable, while tool results and runtime-control prompts are context-only.
- The runtime can route a recognizable JSON tool call or a complete native function missing its outer wrapper. Unrecoverable calls and empty, malformed, or oversized summaries terminate the rollout. A valid task verifier score applies to every interval. A format failure without a score receives zero. GRPO counts the run once and policy loss masks only the failed generation, including its reasoning. Segment critics train on every interval start and token critics train on sampled positions including the failed step.

### Launch voluntary-stopping runs

Run each command separately from the repository root. Both presets use three compactions and a 16,000-token threshold. For each fresh run root, initialize its `latest` pointer to the same base actor with `write_latest_checkpoint`. The Segment Value command disables critic warmup so the two runs collect the same rollout budget.

```bash
scripts/train_iterations.sh --iterations 10 --config configs/train/native_grpo_voluntary_stopping.yaml \
  --latest-root artifacts/train/qwen-bcplus-native-grpo-voluntary-stopping-format-recovery

scripts/train_iterations.sh --iterations 10 --config configs/train/native_segment_gae_voluntary_stopping.yaml \
  --latest-root artifacts/train/qwen-bcplus-native-segment-gae-voluntary-stopping-pre-final-epoch-format-recovery \
  --set training.value_pretraining.enabled=false
```

The Segment GAE preset uses two critic passes on GPUs 0–3. With
`training.value.baseline_timing=pre_final_epoch`, it refreshes segment GAE
targets before each pass and freezes the last pass's starting values for PPO.
With two passes, the actor uses values measured after pass one. With one pass,
it uses the initial critic. Each iteration saves the fully fitted critic for
the next iteration. The preset uses a fresh run root for this timing mode.
The 32-rollout optimizer minibatch is **global**; the 8-prefix training limit
and 8,192 padded-token budget are **per GPU**. Only prefix-end logits are
gathered, so every interval keeps its original rollout weight and frozen GAE
target. Qwen3.5 needs no padding mask here: padding is on the right, and the
causal model is scored only at the last real token. Token-level critics still
use their explicit mask. To fit on one GPU, add `--set 'training.value.gpu_ids=[0]'`.
To compare one GPU with the configured set on saved data, use
`scripts/benchmark_separate_value.py` with this preset and all four GPUs visible.

Two-head critic for research and summary turns
---------------------------------------------

The `hierarchical_gae_value` estimator scores the exact prompt before each
assistant generation. One categorical head evaluates tool and answer turns.
The other evaluates summary requests. Both predict the final verifier reward.
Research targets follow successive turns (`training.value.gae_lambda=0.90`),
including the summary head at a compaction boundary. Summary targets follow
successive summary requests (`training.value.summary_gae_lambda=1.00` gives
Monte Carlo). Both sets of values are frozen before fitting the current batch.
Both heads train with nearest-bin cross-entropy on the 51-point support. For
example, a return of 0.865 selects bin 43 (value 0.86), and its loss is
`-log p[43]`. PPO computes each advantage from the unrounded return and
assigns it to the eligible sampled tokens of that generation.
The critic also fits masked forced answers and malformed generations. Its loss
averages decisions within each rollout and gives each rollout equal weight.

The hierarchical critic batches decision prefixes across GPUs for both fitting
and evaluation. Prefixes longer than `max_prefix_tokens_per_batch` run one per
GPU. For Qwen3.5, all decision anchors precede the right padding, so both heads
can use the backbone's causal attention without a separate padding mask.

For a fresh run, initialize the run root’s `latest` pointer to the base actor
as in the voluntary-stopping runs above.

```bash
scripts/train_iterations.sh --iterations 10 --config configs/train/native_hierarchical_gae_voluntary_stopping.yaml \
  --latest-root artifacts/train/native-hierarchical-gae-voluntary-stopping
```

For the all-Monte-Carlo comparison, add `--set training.value.gae_lambda=1.0`
and use a separate training root.

Token Monte Carlo critic for BrowseComp-Plus
-------------------------------------------

`configs/train/compact_separate_token_mc_ppo.yaml` adds `token_mc_value` with an
independent Qwen3.5-0.8B causal critic and the existing Qwen3.5-9B actor/FSDP
configuration. The benchmark remains `browsecomp`, with the fixed seed-zero
730/100 question split and 50 training questions with four attempts per update.
The two classes are ordered `[0, 1]`. The success-class probability estimates the
final rollout reward immediately **before each sampled assistant token**.
Every sampled token, including reasoning, tool syntax, summaries and sampled
stop tokens, uses the same rollout outcome. Conditioning tokens have no loss.
The training view consumes exact cached IDs and masks without changing any
interval evidence or the token-cache version.

Before critic fitting, the carried critic freezes `A = R - V_old` in float32.
The actor uses these fixed token arrays for every PPO epoch. Critic cross-entropy
averages tokens within each nonempty interval, intervals within a rollout, and
rollouts within each optimizer minibatch. Empty intervals retain their evidence
but have no critic target. Zero advantages still participate in actor accounting.
The actor keeps its existing token reduction, clipping and behavior logprobs.

The launcher automatically warms up the token critic using 50 training questions
and four attempts, with a query-disjoint 40/10 fit/validation split. It selects the
checkpoint with the best rollout/interval/token-weighted validation Brier score;
the actor stays unchanged. Set `training.value_pretraining.enabled=false` for a
cold critic. Interval GAE retains its existing interval-MC warmup.

Token mode derives its anchor from the estimator: `before_each_sampled_token`.
The legacy `training.value.state_anchor` default belongs to interval estimators;
it does not select token granularity. Other anchor overrides are rejected.
Token mode requires two bins, pre-fit timing, exact collection,
all compaction tokens, and the `verl_fsdp` worker. Token and interval critic checkpoints and warmup
artifacts cannot be interchanged, even when their heads have the same shape.

Full intervals cost more critic compute than interval-start prefixes. The preset
starts with fit/eval microbatch one, activation checkpointing, and a 27,000-token
batching budget. Longer intervals are rejected at the training/model capacity;
no context is truncated or split into independently conditioned windows.
Frozen token values and advantages use a digest-checked safetensors shard and a
version-three JSON manifest. Shards live under `token_values/` so vLLM never
interprets them as actor weights. They are bound to the source critic, behavior checkpoint,
tokenizer signature, method, and exact cached evidence. Retries reuse a validated
frozen shard and restart fitting from the committed input actor/critic pair.

Initialize a fresh run's `latest` pointer to the chosen base actor using the
existing `write_latest_checkpoint` helper, then launch:

```bash
/124090467/self-summarization-agent/scripts/train_iterations.sh \
  --iterations 1 \
  --latest-root /124090467/self-summarization-agent/experiments/token-mc-bcplus \
  --config /124090467/self-summarization-agent/configs/train/compact_separate_token_mc_ppo.yaml
```

The matched control is `configs/train/compact_separate_mc_prefit_control.yaml`:
pre-fit, two-bin interval MC with the same backbone, optimizer, warmup budget,
actor objective and data split. Use its separate output root and compare task
success at matched generated-token budgets, reporting critic compute/memory
separately. `compact_separate_token_mc_smoke.yaml` uses two training questions and
shorter budgets solely for integration validation; it is not a benchmark result.

Use the existing explicit `iteration_launcher --eval-only --iteration 1` flow to
evaluate the final checkpoint with the same config and latest root. The separate
`evaluate_value` command also supports frozen token predictions and reports
weighted CE, Brier, calibration, explained variance, token counts and rollout
counts. Research/tool, summary and final-answer strata use authoritative ledger
spans and terminal metadata. Strata are marked unavailable when the training view
has no authoritative token-span metadata. Greedy benchmark evaluation and
sampling-policy calibration probes answer different questions; keep their query
sets disjoint from warmup fitting and selection.

Measured feasibility and release status are recorded in
[`docs/token-mc-validation.md`](docs/token-mc-validation.md). A synthetic critic
memory probe and CPU tests alone do not establish production actor support.
