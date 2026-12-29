"""Compare batched Qwen rescoring with production scores. Never emit cache rows."""
import argparse
import inspect
import json
from pathlib import Path
import time

from self_summarization_agent.jsonl_io import open_jsonl

import torch

from self_summarization_agent.cache_scorer import (
    _CE_SEQUENCE_CHUNK_TOKENS, _encode_shifted_sample_from_text, _pad_token_id_from_tokenizer,
)
from self_summarization_agent.cache_step import build_cache_scorer
from self_summarization_agent.config import load_train_config
from self_summarization_agent.train_step import samples_from_rollout_rows


def _batches(encoded, batch_tokens, projection_tokens):
    # logits_to_keep applies the union of predictor columns to every row.
    batch, columns = [], set()
    for index in sorted(range(len(encoded)), key=lambda i: len(encoded[i][0])):
        ids, _, mask = encoded[index]
        positions = set(mask.nonzero(as_tuple=True)[0].tolist())
        size = len(batch) + 1
        if batch and (size * len(ids) > batch_tokens or size * len(columns | positions) > projection_tokens):
            yield batch, sorted(columns)
            batch, columns = [], set()
        batch.append(index)
        columns.update(positions)
    if batch:
        yield batch, sorted(columns)


@torch.inference_mode()
def batched_scores(scorer, samples, batch_tokens, projection_tokens):
    params = inspect.signature(scorer.model.forward).parameters
    if not {"attention_mask", "logits_to_keep"} <= params.keys():
        raise ValueError("This probe requires a Qwen policy with sparse projection support")
    if not all(s.has_exact_collection_tokens for s in samples):
        raise ValueError("Cache replay requires exact interval IDs")
    encoded = [_encode_shifted_sample_from_text(
        s, tokenizer=scorer.tokenizer, device=torch.device("cpu"), max_sequence_length=scorer.max_sequence_length,
    ) for s in samples]
    device = scorer._model_device()
    results = {}
    for batch, columns in _batches(encoded, batch_tokens, projection_tokens):
        if len(batch) == 1:
            index, = batch
            results[index] = scorer.cache_samples([samples[index]])[0]["reference_logprobs"]
            continue
        rows = [encoded[i][0] for i in batch]
        inputs = torch.nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=_pad_token_id_from_tokenizer(scorer.tokenizer))
        lengths = torch.tensor([len(row) for row in rows])
        attention = (torch.arange(inputs.size(1)) < lengths[:, None]).long()
        logits = scorer.model(input_ids=inputs.to(device), attention_mask=attention.to(device),
                              logits_to_keep=columns, use_cache=False).logits
        projected = torch.tensor(columns, dtype=torch.long)
        for row, index in enumerate(batch):
            _, labels, mask = encoded[index]
            positions = mask.nonzero(as_tuple=True)[0]
            offsets = torch.searchsorted(projected, positions).to(logits.device)
            targets = labels[positions].to(logits.device)
            scores = torch.zeros_like(labels, dtype=torch.float32, device=logits.device)
            positions = positions.to(logits.device)
            for start in range(0, len(positions), _CE_SEQUENCE_CHUNK_TOKENS):
                span = slice(start, start + _CE_SEQUENCE_CHUNK_TOKENS)
                selected = logits[row].index_select(0, offsets[span])
                scores[positions[span]] = -torch.nn.functional.cross_entropy(
                    selected.float(), targets[span], reduction="none")
                del selected
            results[index] = scores.cpu().tolist()
        del logits
    return [results[i] for i in range(len(samples))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "rollouts", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-tokens", type=int, default=32000)
    parser.add_argument("--projection-tokens", type=int, default=12288)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_tokens, args.projection_tokens, args.repeats) < 1 or args.output.exists():
        parser.error("Choose positive budgets, repeats and an unused output path")
    cfg = load_train_config(args.config)
    checkpoint = args.checkpoint.resolve(strict=True)
    with open_jsonl(args.rollouts) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(Path(row["policy_checkpoint_path"]).resolve() != checkpoint for row in rows):
        parser.error("Supply a nonempty cached sample from this checkpoint")
    samples = samples_from_rollout_rows(
        rows, expected_checkpoint_id=checkpoint.name, reward_profile=cfg.benchmark.reward_profile,
        train_compaction_tokens=cfg.training.train_compaction_tokens, retain_critic_only_states=cfg.training.value.enabled)
    scorer = build_cache_scorer(cfg, checkpoint_path=checkpoint)
    report = dict(samples=len(samples), checkpoint=str(checkpoint), batch_tokens=args.batch_tokens,
                  projection_tokens=args.projection_tokens, runs=[])
    for _ in range(args.repeats):
        start = time.monotonic()
        reference = scorer.cache_samples(samples)
        split = time.monotonic()
        candidate = batched_scores(scorer, samples, args.batch_tokens, args.projection_tokens)
        elapsed = time.monotonic() - split
        errors = [abs(a - b) for row, scores in zip(reference, candidate, strict=True)
                  for a, b, keep in zip(row["reference_logprobs"], scores, row["completion_mask"], strict=True) if keep]
        report["runs"].append(dict(reference_seconds=split - start, candidate_seconds=elapsed,
                                   sampled_tokens=len(errors), mean_error=sum(errors) / len(errors), max_error=max(errors)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
