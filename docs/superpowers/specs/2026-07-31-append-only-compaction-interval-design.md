# Append-Only Compaction and Interval Training Design

## TITO amendment (2026-09-05)

Production rollout input is an append-only token ledger, rendered initially with the repository's Qwen chat template. `token_renderer.py` formats only newly appended tool results, terminal controls, separators, and generation headers. It never re-renders sampled history. `token_stream.py` retains sampled IDs and their mask ownership, rejects stale appends, and freezes completed intervals.

Successful compaction is the sole active-context replacement operation. Its request and full sampled summary belong to the old interval; the unchanged system/query and wrapped extracted summary initialize the next interval. Both intervals remain RL samples. GRPO normalizes rewards over distinct rollouts and shares the advantage across their segments. Value-MC retains the frozen interval-start baseline and terminal-return target for each segment.

Collection token schema 3 records append spans and renderer identity. Training cache version 7 prevents implicit reuse of caches from older collection semantics. Resume preflight checks the collection profile before collection/judging/cache completion shortcuts. Failed summaries or unsupported sampled boundaries retain raw output without installing repaired context.

This amendment strengthens any earlier allowance for backend retokenization: production continuations must submit the exact stored token IDs. See `docs/2026-09-05-tito-implementation-plan.md` for the implementation and verification scope.

## Goal

Preserve the model's complete reasoning and action trajectory up to each compaction or final-answer boundary. Compaction must be an ordinary continuation of the active context, not a separately reconstructed request that discards chain-of-thought or divides the trajectory into per-round training samples.

## Runtime Context Contract

The initial interval is:

```text
system instructions
user request
assistant reasoning and action
tool result
assistant reasoning and action
tool result
...
```

Assistant outputs are stored verbatim. Tool results are appended as conditioning messages. The runtime does not rebuild prior reasoning from normalized tool calls.

When the compaction threshold is reached after a completed tool round, the runtime appends the compaction instruction to the end of that unchanged interval and generates the summary as the next assistant message:

```text
system instructions
original user request
<summary>previous compressed agent history</summary> (after the first compaction)
assistant/tool events
...
compaction instruction
assistant compaction reasoning and `<summary>compressed state</summary>`
```

The compaction prompt is concise and does not state the configured summary-body limit. It requires completed thinking followed by compressed agent history inside `<summary>...</summary>`. Because the original user request remains present verbatim in every interval, the summary preserves gathered evidence, conclusions, unresolved work, and next steps without needing to restate the request. Native tool runs apply vLLM’s Qwen reasoning parser to the decoded completion and pass its visible content to summary extraction. Qwen splits at the first decoded `</think>` after an optional `<think>` opener. When thinking is enabled and the closer is absent, Qwen returns only reasoning. Summary extraction stores the body of the first complete summary wrapper in visible content and also accepts nonempty untagged summary prose. The stored body remains the value used for summary metrics and diagnostics. When it becomes the next interval's third message, the runtime wraps that body again in `<summary>...</summary>` to distinguish model-generated compressed history from the original query. A completion with no visible summary fails. An empty summary wrapper produces an `empty_summary` failure. The full raw completion, including thinking and wrappers, remains in the interval trajectory and generated-token accounting.

The compaction prompt does not insert a second copy of the previous compressed state. A valid summary retires the preceding assistant/tool history while preserving the stable task prefix. The next action begins from exactly:

```text
system instructions
original user request
<summary>new compressed agent history</summary>
```

The system instructions and original user request are byte-for-byte identical across intervals. There is no retained raw assistant/tool-event tail after compaction, and only the latest compressed state is carried forward. The complete retired interval remains immutable in its trajectory record.

## Forced-Answer Contract

When a tool-call or episode-token budget forces an answer, the runtime leaves the active interval unchanged, appends the forced-answer instruction, and generates the answer as the next assistant message. The episode-token budget counts model completions and each raw appended tool result once. It does not switch system prompts or reconstruct a special final-answer context.

## Training Sequence Contract

One RL sample represents one complete interval. An interval terminates with one of:

- successful or rejected compaction
- natural final answer
- forced final answer
- malformed model output

The sample contains the full structured message sequence. Its token mask is sparse:

- every assistant-generated token is trainable, including reasoning, tool actions, summary reasoning/body, and final-answer reasoning/body
- system instructions are conditioning-only
- the original user request and any compressed state are conditioning-only
- tool results are conditioning-only
- appended compaction and forced-answer instructions are conditioning-only

Summary and forced-answer generations therefore require no special training rows. They are the final assistant spans in otherwise ordinary interval sequences.

All intervals from one rollout receive the same judged rollout reward. Group-relative advantage is computed at rollout granularity and then broadcast to every interval from that rollout, so rollouts with more compactions do not receive extra independent reward normalization weight.

## Artifact and Cache Contract

Generation-level `turn_records` remain diagnostic metadata. Training consumes `trajectory_records`, which contain:

- a trajectory id and termination kind
- the ordered structured messages
- constituent diagnostic turn ids
- assistant-completion count
- optional sparse token cache

Trajectory schema version 3 records the stable system-plus-original-query prefix contract and must not be mixed with earlier rollout rows during resume or training. Training cache version 6 tokenizes the entire interval once, masks only assistant targets, records whether reference log probabilities came from raw vLLM rollout logits or policy rescoring, and stores those probabilities aligned with the sparse mask. It also stores the exact first-generation prompt length as the interval-start value-state anchor. Rollout-native values require exact token-prefix alignment and explicit full-vocabulary scores for every generation in the interval. vLLM applies structured-output masks before computing decode log probabilities. Preserve those sampled scores as evidence. For PPO, rescore affected intervals and legacy intervals with ambiguous score provenance using the behavior checkpoint and exact collected token IDs. An interval that exceeds the configured training sequence length is rejected; its prefix is never left-truncated because truncation would violate the system/state/trajectory contract.

## Failure Semantics

Malformed actions, summaries over the configured body limit, and empty compressed states terminate with a penalized status. The failed boundary output remains in the interval sample, and every interval in the failed rollout receives the terminal negative reward. A rejected summary is never installed as the next compressed state.
