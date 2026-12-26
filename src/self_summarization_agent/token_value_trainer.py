"""Batched causal critic passes at sampled tokens or generation boundaries."""

import random
import time
from dataclasses import dataclass

import torch

from .token_value import critic_token_positions, token_diagnostics, validate_token_samples
from .value_model import expected_categorical_value, outcome_log_losses, nearest_bin_indices
from .hierarchical_value import decision_spans, decision_diagnostics
from .separate_value import sample_key


@dataclass
class PreparedTokens:
    prefixes: list
    lengths: list
    positions: list
    position_tensors: list
    summary_masks: list | None = None
    collate_seconds: float = 0.0
    batches: int = 0
    replica_batches: int = 0


class TokenValueTrainerMixin:
    def _prepare_tokens(self, samples, max_sequence_length=None, *, require_reference_logprobs=True):
        validate_token_samples(samples, max_sequence_length, require_reference_logprobs=require_reference_logprobs,
                               reward_profile=self.config.reward_profile)
        capacity = self.model.config.max_position_embeddings
        vocab = self.model.get_input_embeddings().num_embeddings
        if any(
            len(s.input_ids) > capacity
            or any(t >= vocab for t in s.collection_full_token_ids)
            for s in samples
        ):
            raise ValueError(
                "Full token interval exceeds critic capacity or vocabulary; never truncate"
            )
        summary_masks = None
        if self.hierarchical:
            decisions = [decision_spans(s) for s in samples]
            positions = [[start - 1 for start, _, _ in spans] for spans in decisions]
            summary_masks = [torch.tensor([kind == "summary" for _, _, kind in spans]) for spans in decisions]
            # The last committed prompt may have a zero-token malformed completion.
            prefixes = [s.collection_full_token_ids[:p[-1] + 1] for s, p in zip(samples, positions)]
            if any(len(prefix) > capacity for prefix in prefixes):
                raise ValueError("Decision prompt exceeds critic capacity")
        else:
            positions = [critic_token_positions(s) for s in samples]
            prefixes = [s.input_ids for s in samples]
        return PreparedTokens(
            [torch.tensor(ids, dtype=torch.long) for ids in prefixes],
            [len(ids) for ids in prefixes],
            positions,
            [torch.tensor(p, dtype=torch.long) for p in positions],
            summary_masks,
        )

    def _token_logits(self, prepared, indices):
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        started = time.monotonic()
        ids = torch.nn.utils.rnn.pad_sequence(
            [prepared.prefixes[i] for i in indices], batch_first=True, padding_value=pad)
        lengths = torch.tensor([prepared.lengths[i] for i in indices])
        positions = torch.nn.utils.rnn.pad_sequence(
            [prepared.position_tensors[i] for i in indices], batch_first=True)
        fields = [ids, lengths, positions]
        if prepared.summary_masks is not None:
            fields.append(torch.nn.utils.rnn.pad_sequence(
                [prepared.summary_masks[i] for i in indices], batch_first=True))
        if prepared.summary_masks is not None and self.config.batch_decision_transfers:
            # Transfer one pinned buffer and restore the original shapes and
            # dtypes before DataParallel splits rows across replicas.
            packed = self._to_device(torch.cat([t.reshape(-1) for t in fields]))
            parts = packed.split([t.numel() for t in fields])
            inputs = [part.view(t.shape).to(t.dtype) for part, t in zip(parts, fields, strict=True)]
        else:
            inputs = [self._to_device(t) for t in fields]
        prepared.collate_seconds += time.monotonic() - started
        prepared.batches += 1
        prepared.replica_batches += len(ids.chunk(len(self._value_devices)))
        logits = self._value_forward(*inputs)
        return [logits[row, :len(prepared.positions[i])] for row, i in enumerate(indices)]

    def evaluate_tokens(self, samples, *, require_reference_logprobs=True):
        prepared = self._prepare_tokens(samples, require_reference_logprobs=require_reference_logprobs)
        return self._evaluate_tokens(samples, prepared)

    def _evaluate_tokens(self, samples, prepared):
        values, losses = [[] for _ in samples], [[] for _ in samples]
        modes = self.model.training, self.head.training
        devices = self._value_devices if self.device.type == "cuda" else []
        try:
            self.model.eval()
            self.head.eval()
            with torch.random.fork_rng(devices=devices), torch.inference_mode(), self._evaluation_replicas():
                eligible = [i for i, p in enumerate(prepared.positions) if p]
                for indices in self._batches(
                    prepared, eligible, self.config.eval_prefix_microbatch_size or 1
                ):
                    chunks = self._token_logits(prepared, indices)
                    logits = torch.cat(chunks).float()
                    rewards = torch.cat([
                        torch.full((len(chunk),), samples[i].reward,
                                   device=self.device, dtype=torch.float32)
                        for i, chunk in zip(indices, chunks)
                    ])
                    batch_values = expected_categorical_value(logits, self.config.reward_profile).cpu().tolist()
                    batch_losses = outcome_log_losses(logits, rewards, self.config.reward_profile).cpu().tolist()
                    offset = 0
                    for i, chunk in zip(indices, chunks):
                        end = offset + len(chunk)
                        values[i], losses[i] = batch_values[offset:end], batch_losses[offset:end]
                        offset = end

        finally:
            self.model.train(modes[0])
            self.head.train(modes[1])
        return values, losses

    def sparse_diagnostics(self, samples, values, losses, *, prefix, detailed=True):
        if self.hierarchical:
            return decision_diagnostics(samples, values, losses, prefix=prefix, detailed=detailed,
                                        reward_profile=self.config.reward_profile)
        return token_diagnostics(samples, values, losses, prefix=prefix, detailed=detailed)

    def fit_tokens(self, samples, *, max_sequence_length=None, decision_targets=None):
        started = time.monotonic()
        prepared = self._prepare_tokens(samples, max_sequence_length)
        targets = None
        if self.hierarchical:
            if decision_targets is None or set(decision_targets) != {sample_key(s) for s in samples}:
                raise ValueError("Missing frozen generation targets")
            flat_targets = []
            counts = []
            for s, positions in zip(samples, prepared.positions):
                values = decision_targets[sample_key(s)]
                if len(values) != len(positions):
                    raise ValueError("Frozen targets must cover every decision")
                flat_targets.extend(values)
                counts.append(len(values))
            labels = nearest_bin_indices(torch.tensor(flat_targets, dtype=torch.float64),
                                         self.config.num_bins, self.config.reward_profile)
            targets = labels.split(counts)
        prepare_seconds = time.monotonic() - started
        rollouts = {}
        for i, s in enumerate(samples):
            if prepared.positions[i]:
                rollouts.setdefault(s.rollout_id, []).append(i)
        keys = list(rollouts)
        # Give every rollout equal mass. The hierarchy averages decisions across
        # the entire rollout, while token MC first gives each interval equal mass.
        interval_weights = {}
        for indices in rollouts.values():
            counts = [len(prepared.positions[i]) if self.hierarchical else 1 for i in indices]
            total_count = sum(counts)
            interval_weights.update((i, count / total_count) for i, count in zip(indices, counts))
        initial = self.update_count
        padded = 0
        mass = 0.0
        if self.device.type == "cuda":
            for device in self._value_devices:
                torch.cuda.reset_peak_memory_stats(device)
        metrics = self.kernel_diagnostics()
        metrics["value/detailed_diagnostics"] = self.detailed_diagnostics
        if self.config.eval_before_fit:
            before, before_losses = self._evaluate_tokens(samples, prepared)
            metrics.update(
                self.sparse_diagnostics(
                    samples,
                    before,
                    before_losses,
                    prefix="value/eval_before",
                    detailed=self.detailed_diagnostics,
                )
            )
        norm = 0.0
        prepared.collate_seconds = 0.0
        prepared.batches = prepared.replica_batches = 0
        update_started = time.monotonic()
        for epoch in range(self.config.fitting_epochs):
            random.Random(self.config.seed + self.update_count + epoch).shuffle(keys)
            self.model.train()
            self.head.train()
            total = torch.zeros((), device=self.device)
            for start in range(0, len(keys), self.config.rollout_minibatch_size):
                selected = keys[start : start + self.config.rollout_minibatch_size]
                weights = {
                    i: interval_weights[i] / len(selected)
                    for r in selected
                    for i in rollouts[r]
                }
                self.optimizer.zero_grad(set_to_none=True)
                for indices in self._batches(
                    prepared, weights, self.config.prefix_microbatch_size
                ):
                    logits = self._token_logits(prepared, indices)
                    counts = [len(chunk) for chunk in logits]
                    combined = torch.cat(logits).float()
                    if targets is None:
                        rewards = self._to_device(torch.tensor([samples[i].reward for i in indices])).repeat_interleave(
                            torch.tensor(counts, device=self.device), output_size=sum(counts))
                        losses = outcome_log_losses(combined, rewards)
                    else:
                        labels = self._to_device(torch.cat([targets[i] for i in indices]))
                        losses = torch.nn.functional.cross_entropy(combined, labels, reduction="none")
                    token_weights = self._to_device(torch.tensor([
                        weights[i] / count for i, count in zip(indices, counts)
                    ])).repeat_interleave(torch.tensor(counts, device=self.device), output_size=sum(counts))
                    loss = (losses * token_weights).sum()
                    total += loss.detach() * len(selected)
                    mass += sum(weights[i] for i in indices)
                    loss.backward()
                    padded += len(indices) * max(prepared.lengths[i] for i in indices)
                norm = torch.nn.utils.clip_grad_norm_(
                    [*self.model.parameters(), *self.head.parameters()],
                    self.config.max_grad_norm,
                    error_if_nonfinite=True,
                )
                self.optimizer.step()
                self.update_count += 1
                self._progress(
                    "critic_token_fit",
                    epoch=epoch + 1,
                    completed_rollouts=start + len(selected),
                    rollout_count=len(keys),
                )
            metrics[f"value/epoch_{epoch + 1}/target_ce"] = float(total) / max(1, len(keys))
            if (
                epoch + 1 < self.config.fitting_epochs
                and self.config.eval_every_n_epochs
                and (epoch + 1) % self.config.eval_every_n_epochs == 0
            ):
                intermediate, intermediate_losses = self._evaluate_tokens(
                    samples, prepared
                )
                metrics.update(
                    self.sparse_diagnostics(
                        samples,
                        intermediate,
                        intermediate_losses,
                        prefix=f"value/epoch_{epoch + 1}",
                        detailed=self.detailed_diagnostics,
                    )
                )
        self.synchronize()
        update_seconds = time.monotonic() - update_started
        metrics["value/train_collate_submit_seconds"] = prepared.collate_seconds
        metrics["value/train_microbatches"] = prepared.batches
        metrics["value/train_mean_active_replicas"] = prepared.replica_batches / max(1, prepared.batches)
        metrics["value/train_padding_fraction"] = (1 - sum(
            prepared.lengths[i] for indices in rollouts.values() for i in indices
        ) * self.config.fitting_epochs / padded) if padded else 0.0
        if self.device.type == "cuda":
            for rank, device in enumerate(self._value_devices):
                metrics[f"value/gpu_{rank}/peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                metrics[f"value/gpu_{rank}/peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        evaluation_started = time.monotonic()
        values, losses = self._evaluate_tokens(samples, prepared)
        evaluation_seconds = time.monotonic() - evaluation_started
        elapsed = time.monotonic() - started
        metrics.update(
            self.sparse_diagnostics(
                samples,
                values,
                losses,
                prefix="value/eval_after",
                detailed=self.detailed_diagnostics,
            )
        )
        metrics.update(
            {
                "value/data_parallel_devices": len(self._value_devices),
                "value/optimizer_step_count": self.update_count - initial,
                "value/total_optimizer_steps": self.update_count,
                "value/fit_seconds": elapsed,
                "value/sequence_prepare_seconds": prepare_seconds,
                "value/update_seconds": update_seconds,
                "value/final_evaluation_seconds": evaluation_seconds,
                "value/last_gradient_norm": float(norm),
                "value/effective_weight_mass": mass,
                "value/padded_tokens": padded,
                "value/full_interval_tokens_processed": sum(
                    prepared.lengths[i] for r in rollouts.values() for i in r
                )
                * self.config.fitting_epochs,
                "value/full_interval_tokens_per_second": sum(
                    prepared.lengths[i] for r in rollouts.values() for i in r
                )
                * self.config.fitting_epochs
                / max(elapsed, 1e-9),
                ("value/decisions_per_second" if self.hierarchical else "value/tokens_per_second"): sum(map(len, values))
                * self.config.fitting_epochs
                / max(elapsed, 1e-9),
                "value/peak_memory_bytes": torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0,
            }
        )
        return values, metrics
