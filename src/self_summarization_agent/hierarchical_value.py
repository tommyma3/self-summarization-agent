"""Training views of exact generation boundaries and two-timescale lambda returns."""
from __future__ import annotations

import math

from .separate_value import sample_key
from .token_value import TokenAdvantages


def decision_spans(sample):
    """Return (prompt length, completion end, generation kind) for each decision."""
    bounds = sample.generation_bounds
    if not bounds or bounds[0][0] != sample.state_prefix_length:
        raise ValueError("Missing exact generation prompt boundaries")

    if sample.collection_token_spans is not None:
        headers = {s["end"]: s["kind"].removesuffix("_header") for s in sample.collection_token_spans
                   if not s["sampled"] and s["kind"].endswith("_header")}
        if set(headers) != {start for start, _ in bounds}:
            raise ValueError("Generation prompts and ledger headers disagree")
        decisions = [(start, end, headers[start]) for start, end in bounds]
        sampled = [(s["start"], s["end"], s["kind"]) for s in sample.collection_token_spans if s["sampled"]]
        if sampled != [d for d in decisions if d[0] != d[1]]:
            raise ValueError("Generation completions and sampled ledger spans disagree")
    else:
        # Older exact records identify compaction/forced answer at the interval boundary.
        # The runtime gives a failed summary a summary turn ID even when its body is empty.
        last_kind = {"compaction": "summary", "forced_answer": "forced_answer"}.get(sample.trainable_kind, "action")
        if sample.trainable_kind == "malformed":
            if len(sample.generation_turn_ids) != len(bounds):
                raise ValueError("Missing legacy malformed generation identity")
            turn_id = sample.generation_turn_ids[-1]
            if isinstance(turn_id, str) and turn_id.startswith("summary-"):
                last_kind = "summary"
            elif not isinstance(turn_id, str) or not (turn_id.startswith("tool-") or turn_id == "final-answer"):
                raise ValueError("Unrecognized legacy malformed generation identity")
        decisions = [(start, end, last_kind if i == len(bounds) - 1 else "action")
                     for i, (start, end) in enumerate(bounds)]

    mask = sample.collection_assistant_token_mask
    previous = 0
    for start, end, kind in decisions:
        if not previous <= start <= end <= len(mask) or start < 1 or kind not in {"action", "summary", "forced_answer"}:
            raise ValueError("Invalid decision bounds or generation kind")
        if any(mask[previous:start]) or not all(mask[start:end]):
            raise ValueError("Decision does not own its exact sampled tokens")
        previous = end
    if any(mask[previous:]) or any(kind != "action" for _, _, kind in decisions[:-1]):
        raise ValueError("Invalid interval decision sequence")
    expected = {"compaction": "summary", "forced_answer": "forced_answer"}.get(sample.trainable_kind, "action")
    if sample.trainable_kind != "malformed" and decisions[-1][2] != expected:
        raise ValueError("Generation kind disagrees with interval termination")
    return decisions


def hierarchical_rows(samples, chains, old_values, config):
    """Read complete rollouts backwards, with separate successors for each clock."""
    by_key = {sample_key(s): s for s in samples}
    chain_keys = [tuple(item["key"]) for chain in chains for item in chain]
    if len(chain_keys) != len(by_key) or set(chain_keys) != set(by_key) or set(old_values) != set(by_key):
        raise ValueError("Hierarchical returns require a complete ordered rollout chain")
    rows = {}
    for chain in chains:
        # With no successor the return is exactly the terminal verifier reward.
        reward = chain[-1]["reward"]
        research_return = summary_return = reward
        for item in reversed(chain):
            key = tuple(item["key"])
            spans = decision_spans(by_key[key])
            values = old_values[key]
            targets = []
            for (_, _, kind), value in reversed(list(zip(spans, values, strict=True))):
                if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Invalid frozen decision value")
                target = summary_return if kind == "summary" else research_return
                targets.append(target)
                if kind == "summary":
                    summary_return = (1 - config.summary_gae_lambda) * value + config.summary_gae_lambda * target
                research_return = (1 - config.gae_lambda) * value + config.gae_lambda * target
            targets.reverse()
            rows[key] = {"key": list(key), "decisions": [list(span) for span in spans],
                         "value": list(values), "target": targets,
                         "advantage": [t - v for t, v in zip(targets, values, strict=True)]}
    return rows


def policy_advantages(sample, row):
    positions, values = [], []
    for (start, end, _), advantage in zip(row["decisions"], row["advantage"], strict=True):
        for pos in range(start - 1, end - 1):
            if sample.completion_mask[pos]:
                positions.append(pos)
                values.append(advantage)
    return TokenAdvantages(tuple(positions), tuple(values))


def decision_diagnostics(samples, values, losses, *, prefix, reward_profile, detailed=True):
    from .value_diagnostics import prediction_metrics

    groups = {"": [], "research/": [], "summary/": []}
    for sample, predictions, errors in zip(samples, values, losses, strict=True):
        for (_, _, kind), prediction, loss in zip(decision_spans(sample), predictions, errors, strict=True):
            entry = (sample.reward, prediction, loss, sample.rollout_id)
            groups[""].append(entry)
            groups["summary/" if kind == "summary" else "research/"].append(entry)
    result = {}
    for role, entries in groups.items():
        metrics = (prediction_metrics(*zip(*entries), reward_profile=reward_profile, detailed=detailed)
                   if entries else {"state_count": 0})
        result.update({f"{prefix}/{role}{key}": value for key, value in metrics.items()})
    return result
