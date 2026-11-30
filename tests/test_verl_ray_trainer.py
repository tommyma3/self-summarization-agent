from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from self_summarization_agent.config import CompactionValueConfig, ModelConfig, TrainingConfig
from self_summarization_agent.trajectory import RLSample
from self_summarization_agent import verl_ray_trainer
from self_summarization_agent.verl_ray_trainer import (
    VerlRayPolicyTrainer,
    VerlFSDPWorkerGroup,
    _extract_compaction_value_rows,
    _extract_worker_metrics,
    build_verl_actor_dataproto,
    build_verl_fsdp_worker_config,
    build_verl_value_actor_dataproto,
    build_verl_value_probe_dataproto,
)


class FakeDataProto:
    def __init__(self, payload, meta_info):
        self.batch = {key: value for key, value in payload.items() if isinstance(value, torch.Tensor)}
        self.non_tensor_batch = {key: value for key, value in payload.items() if not isinstance(value, torch.Tensor)}
        self.meta_info = dict(meta_info)

    @classmethod
    def from_single_dict(cls, payload, meta_info=None):
        return cls(payload, meta_info or {})

    def __len__(self):
        if not self.batch:
            return 0
        return next(iter(self.batch.values())).shape[0]


class FakeNumpy:
    @staticmethod
    def array(values, dtype=None):
        return list(values)


def sample(turn_id: str, reward: float, reference_logprob: float) -> RLSample:
    return RLSample(
        query_id="q1",
        turn_id=turn_id,
        prompt="prompt",
        completion="completion",
        reward=reward,
        trainable_kind="tool",
        input_ids=[10, 11, 12],
        labels=[11, 12, 13],
        completion_mask=[False, True, True],
        reference_logprob=reference_logprob,
        reference_logprobs=[0.0, reference_logprob - 0.25, reference_logprob + 0.25],
    )


def patch_fake_dataproto(monkeypatch) -> None:
    monkeypatch.setattr(
        verl_ray_trainer,
        "_require_verl_ray",
        lambda: (FakeNumpy, object(), FakeDataProto),
    )


def test_driver_imports_worker_dependencies_before_starting_ray(monkeypatch):
    events = []
    ray = SimpleNamespace(is_initialized=lambda: False, init=lambda **kwargs: events.append("ray.init"))
    monkeypatch.setattr(verl_ray_trainer, "_require_verl_ray", lambda: (FakeNumpy, ray, FakeDataProto))
    monkeypatch.setattr(verl_ray_trainer, "_require_verl_worker_group", lambda: events.append("imports"))
    monkeypatch.setattr(verl_ray_trainer, "VerlFSDPWorkerGroup", lambda *args: events.append("workers"))

    VerlRayPolicyTrainer(ModelConfig(model_path="/models/policy"), TrainingConfig(), "base")

    assert events == ["imports", "ray.init", "workers"]


def test_build_verl_fsdp_worker_config_maps_repo_training_knobs() -> None:
    model_config = ModelConfig(model_path="/models/policy", dtype="bfloat16", trust_remote_code=True)
    training_config = TrainingConfig(
        backend="verl_ray",
        group_size=4,
        update_epochs=3,
        minibatch_size=8,
        gradient_accumulation_microbatch_size=2,
        learning_rate=2e-6,
        max_grad_norm=0.7,
        activation_checkpointing=True,
    )
    training_config.verl.worker_backend = "verl_fsdp"
    training_config.verl.fsdp.strategy = "fsdp2"
    training_config.verl.fsdp.ppo_micro_batch_size_per_gpu = 2
    training_config.verl.fsdp.ppo_max_token_len_per_gpu = 32768
    training_config.verl.fsdp.use_torch_compile = False

    training_config.verl.fsdp.sparse_policy_head = True
    training_config.verl.fsdp.zero_advantage_forward_only = True

    config = build_verl_fsdp_worker_config(model_config, training_config)

    assert config["model"]["path"] == "/models/policy"
    assert config["model"]["trust_remote_code"] is True
    assert config["model"]["enable_gradient_checkpointing"] is True
    assert config["actor"]["strategy"] == "fsdp2"
    assert config["actor"]["ppo_mini_batch_size"] == 8
    assert config["actor"]["ppo_micro_batch_size_per_gpu"] == 2
    assert config["actor"]["ppo_max_token_len_per_gpu"] == 32768
    assert config["actor"]["clip_ratio"] == training_config.clip_range
    assert config["actor"]["optim"]["lr"] == 2e-6
    assert config["actor"]["optim"]["clip_grad"] == 0.7
    assert config["actor"]["checkpoint"]["save_contents"] == ["hf_model"]
    assert config["actor"]["fsdp_config"]["strategy"] == "fsdp2"
    assert config["actor"]["fsdp_config"]["use_torch_compile"] is False
    assert config["compaction_value"]["enabled"] is False
    assert config["sparse_policy_head"] and config["zero_advantage_forward_only"]
    training_config.value.enabled = True
    value_config = build_verl_fsdp_worker_config(model_config, training_config)
    assert not value_config["sparse_policy_head"] and not value_config["zero_advantage_forward_only"]
    training_config.value.architecture = "separate"
    separate_config = build_verl_fsdp_worker_config(model_config, training_config)
    assert separate_config["sparse_policy_head"] and separate_config["zero_advantage_forward_only"]


def test_verl_actor_batch_preserves_sparse_interval_token_order(monkeypatch) -> None:
    patch_fake_dataproto(monkeypatch)
    interval = sample("trajectory-1", 1.0, -0.5)
    interval.completion_mask = [True, False, True]

    batch = build_verl_actor_dataproto([interval], [1.0], checkpoint_id="step-00001")

    assert batch.batch["prompts"].values().tolist() == [10]
    assert batch.batch["responses"].values().tolist() == [11, 12, 13]
    assert batch.batch["input_ids"].values().tolist() == [10, 11, 12, 13]
    assert batch.batch["response_mask"].values().tolist() == [True, False, True]
    assert batch.batch["old_log_probs"].values().tolist() == [0.0, -0.75, -0.25]
    assert batch.meta_info["train_tokens"] == 2


def test_verl_actor_batch_zero_masks_alignment_padding(monkeypatch) -> None:
    patch_fake_dataproto(monkeypatch)
    first = sample("trajectory-1", 1.0, -0.5)
    second = sample("trajectory-2", 0.0, -0.25)

    batch = build_verl_actor_dataproto(
        [first, second],
        [0.75, -0.5],
        checkpoint_id="step-00001",
        alignment=4,
    )

    assert batch.batch["input_ids"].unbind()[0].tolist() == [10, 11, 12, 13]
    assert batch.batch["response_mask"].unbind()[0].tolist() == [False, True, True]
    assert batch.batch["response_mask"].unbind()[2].tolist() == [False, False, False]
    assert batch.batch["response_mask"].unbind()[3].tolist() == [False, False, False]
    assert batch.batch["advantages"].unbind()[2].tolist() == [0.0, 0.0, 0.0]
    assert batch.meta_info["sample_count"] == 2
    assert batch.meta_info["padded_sample_count"] == 4
    assert batch.meta_info["padding_sample_count"] == 2
    assert batch.meta_info["train_tokens"] == 4


def test_verl_value_batches_preserve_prefix_and_zero_weight_alignment_padding(monkeypatch) -> None:
    patch_fake_dataproto(monkeypatch)
    first = sample("trajectory-1", 1.0, -0.5)
    first.rollout_id = "q1:0"
    first.state_prefix_length = 2
    second = sample("trajectory-2", 0.0, -0.25)
    second.rollout_id = "q1:1"
    second.state_prefix_length = 1

    probe = build_verl_value_probe_dataproto(
        [first, second],
        checkpoint_id="step-00001",
        alignment=4,
    )
    actor = build_verl_value_actor_dataproto(
        [first, second],
        advantages=[0.75, -0.5],
        value_weights=[0.5, 0.5],
        checkpoint_id="step-00001",
        alignment=4,
    )

    assert probe.batch["input_ids"].unbind()[0].tolist() == [10, 11]
    assert probe.batch["input_ids"].unbind()[1].tolist() == [10]
    assert probe.batch["state_prefix_lengths"].tolist() == [2, 1, 1, 1]
    assert probe.batch["value_valid_mask"].tolist() == [True, True, False, False]
    assert actor.batch["input_ids"].unbind()[0].tolist() == [10, 11, 12, 13]
    assert actor.batch["response_mask"].unbind()[0].tolist() == [False, True, True]
    assert actor.batch["response_mask"].unbind()[2].tolist() == [False, False, False]
    assert actor.batch["value_weights"].tolist() == [0.5, 0.5, 0.0, 0.0]
    assert actor.batch["sample_indices"].tolist() == [0, 1, -1, -1]
    assert actor.meta_info["sample_count"] == 2
    assert actor.meta_info["padding_sample_count"] == 2


def test_verl_fsdp_step_uses_native_worker_group(monkeypatch, tmp_path: Path) -> None:
    patch_fake_dataproto(monkeypatch)
    training_config = TrainingConfig(backend="verl_ray", group_size=2)
    training_config.verl.worker_backend = "verl_fsdp"

    class FakeWorkerGroup:
        data_parallel_size = 1

        def __init__(self):
            self.batch = None

        def update_actor(self, batch):
            self.batch = batch
            return {
                "loss": [0.2],
                "actor/pg_loss": [0.2],
                "actor/ppo_kl": [0.03],
                "actor/pg_clipfrac": [0.4],
            }

    fake_worker = FakeWorkerGroup()
    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.model_config = ModelConfig(model_path=str(tmp_path))
    trainer.training_config = training_config
    trainer.checkpoint_id = "step-00001"
    trainer._ray = None
    trainer._worker_group = fake_worker
    trainer._owns_ray = False
    trainer._last_batch_meta = {}
    trainer.progress_path = None

    metrics = trainer.step({"q1": [sample("low", 0.0, -0.5), sample("high", 2.0, -0.25)]})

    assert fake_worker.batch is not None
    assert metrics.sample_count == 2
    assert metrics.loss == 0.2
    assert metrics.mean_policy_kl == 0.03
    assert metrics.clip_fraction == 0.4
    assert metrics.optimizer_step_count == 1
    assert metrics.extra_metrics["verl_ray/worker_backend"] == "verl_fsdp"
    assert metrics.extra_metrics["verl_fsdp/contributing_sample_count"] == 2


def test_grpo_fsdp_step_keeps_zero_variance_group_traces(monkeypatch, tmp_path: Path) -> None:
    patch_fake_dataproto(monkeypatch)
    training_config = TrainingConfig(backend="verl_ray", group_size=4)
    training_config.verl.worker_backend = "verl_fsdp"

    class FakeWorkerGroup:
        data_parallel_size = 1

        def __init__(self):
            self.batches = []

        def update_actor(self, batch):
            self.batches.append(batch)
            return {"actor/pg_loss": [0.1], "actor/ppo_kl": [0.01], "actor/pg_clipfrac": [0.0]}

    fake_worker = FakeWorkerGroup()
    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.model_config = ModelConfig(model_path=str(tmp_path))
    trainer.training_config = training_config
    trainer.checkpoint_id = "step-00001"
    trainer._ray = None
    trainer._worker_group = fake_worker
    trainer._owns_ray = False
    trainer._last_batch_meta = {}
    trainer.progress_path = None

    # Every rollout in the group shares the same reward: the group-normalized
    # advantage is exactly zero for all traces, but the frozen-advantage
    # update keeps them, so GRPO must as well.
    metrics = trainer.step(
        {"q1": [sample("a", 1.0, -0.5), sample("b", 1.0, -0.25), sample("c", 1.0, -0.125)]}
    )

    assert len(fake_worker.batches) == 1
    batch = fake_worker.batches[0]
    assert list(batch.non_tensor_batch["turn_ids"]) == ["a", "b", "c"]
    for advantage in batch.batch["advantages"].unbind():
        assert advantage.tolist() == [0.0, 0.0, 0.0]
    assert metrics.optimizer_step_count == 1
    assert metrics.extra_metrics["verl_fsdp/contributing_sample_count"] == 3


def test_grpo_fsdp_step_pads_minibatches_without_dropping_traces(monkeypatch, tmp_path: Path) -> None:
    patch_fake_dataproto(monkeypatch)
    training_config = TrainingConfig(
        backend="verl_ray", group_size=2, minibatch_size=4, update_epochs=2
    )
    training_config.verl.worker_backend = "verl_fsdp"

    class FakeWorkerGroup:
        data_parallel_size = 4

        def __init__(self):
            self.batches = []

        def update_actor(self, batch):
            self.batches.append(batch)
            return {"actor/pg_loss": [0.1], "actor/ppo_kl": [0.01], "actor/pg_clipfrac": [0.0]}

    samples = [sample(f"trace-{index}", 1.0 if index % 2 == 0 else 0.0, -0.5) for index in range(6)]
    fake_worker = FakeWorkerGroup()
    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.model_config = ModelConfig(model_path=str(tmp_path))
    trainer.training_config = training_config
    trainer.checkpoint_id = "step-00001"
    trainer._ray = None
    trainer._worker_group = fake_worker
    trainer._owns_ray = False
    trainer._last_batch_meta = {}
    trainer.progress_path = None

    grouped = {f"q{index}": [samples[index]] for index in range(6)}
    metrics = trainer.step(grouped)

    # 6 traces, minibatch 4, 2 epochs: chunks of [4, 2] per epoch, all traces
    # used every epoch; the short chunk is padded, never trimmed.
    assert len(fake_worker.batches) == 4
    first_epoch = fake_worker.batches[:2]
    epoch_turn_ids = [list(batch.non_tensor_batch["turn_ids"]) for batch in first_epoch]
    assert epoch_turn_ids[0] == ["trace-0", "trace-1", "trace-2", "trace-3"]
    assert epoch_turn_ids[1][:2] == ["trace-4", "trace-5"]
    short_chunk = first_epoch[1]
    assert short_chunk.meta_info["global_batch_size"] == 2
    assert short_chunk.meta_info["padded_sample_count"] == 4
    assert short_chunk.meta_info["padding_sample_count"] == 2
    assert short_chunk.batch["response_mask"].unbind()[2].tolist() == [False, False, False]
    assert short_chunk.batch["response_mask"].unbind()[3].tolist() == [False, False, False]
    assert metrics.optimizer_step_count == 4
    assert metrics.extra_metrics["verl_fsdp/contributing_sample_count"] == 6
    assert metrics.extra_metrics["verl_fsdp/train_tokens"] == 24


def test_verl_fsdp_value_step_uses_frozen_values_and_zero_weight_padding(monkeypatch, tmp_path: Path) -> None:
    patch_fake_dataproto(monkeypatch)
    training_config = TrainingConfig(
        backend="verl_ray",
        advantage_estimator="compaction_mc_value",
        value=CompactionValueConfig(enabled=True),
        minibatch_size=4,
    )
    training_config.verl.worker_backend = "verl_fsdp"

    class FakeValueWorkerGroup:
        data_parallel_size = 1

        def __init__(self):
            self.probe_batch = None
            self.actor_batch = None

        def evaluate_compaction_values(self, batch):
            self.probe_batch = batch
            return [0.625, 0.375], [0.47, 0.47]

        def update_actor(self, batch):
            self.actor_batch = batch
            return {
                "loss": [0.4],
                "actor/pg_loss": [0.2],
                "actor/ppo_kl": [0.03],
                "actor/pg_clipfrac": [0.1],
                "value/loss": [0.4],
            }

    positive = sample("positive", 1.0, -0.5)
    positive.rollout_id = "q1:0"
    positive.state_prefix_length = 2
    negative = sample("negative", 0.0, -0.25)
    negative.rollout_id = "q1:1"
    negative.state_prefix_length = 1
    fake_worker = FakeValueWorkerGroup()
    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.model_config = ModelConfig(model_path=str(tmp_path))
    trainer.training_config = training_config
    trainer.checkpoint_id = "step-00001"
    trainer._ray = None
    trainer._worker_group = fake_worker
    trainer._owns_ray = False
    trainer._last_batch_meta = {}
    trainer.progress_path = None

    metrics = trainer.step({"q1": [positive, negative]})

    assert fake_worker.probe_batch is not None
    assert fake_worker.actor_batch is not None
    advantages = fake_worker.actor_batch.batch["advantages"].unbind()
    assert advantages[0].tolist() == [0.375, 0.375, 0.375]
    assert advantages[1].tolist() == [-0.375, -0.375, -0.375]
    assert fake_worker.actor_batch.batch["value_weights"].tolist() == [0.5, 0.5, 0.0, 0.0]
    assert fake_worker.actor_batch.batch["value_valid_mask"].tolist() == [True, True, False, False]
    assert metrics.sample_count == 2
    assert metrics.mean_advantage == 0.0
    assert metrics.extra_metrics["value/classification_accuracy"] == 1.0
    assert metrics.extra_metrics["verl_ray/worker_backend"] == "verl_fsdp"


def test_extract_compaction_value_rows_flattens_nested_per_state_outputs() -> None:
    """verl postprocess returns per-state tensors as jagged nested tensors.

    The value worker deliberately keeps each value/index one-dimensional so
    verl's unbind+nested construction does not receive zero-dimensional scalars.
    Extraction must flatten those nested buffers back to rows.
    """
    values = torch.nested.as_nested_tensor(
        [torch.tensor([0.1]), torch.tensor([-0.2]), torch.tensor([0.3])],
        layout=torch.jagged,
    )
    indices = torch.nested.as_nested_tensor(
        [torch.tensor([2]), torch.tensor([0]), torch.tensor([1])],
        layout=torch.jagged,
    )
    rows = _extract_compaction_value_rows({"compaction_values": values, "sample_indices": indices})
    assert [index for index, _ in rows] == [2, 0, 1]
    assert [value for _, value in rows] == pytest.approx([0.1, -0.2, 0.3])


def test_extract_worker_metrics_reduces_verl_metric_payloads() -> None:
    """Engine metrics arrive as all-gathered lists of Metric aggregators and scalars."""
    verl_metric = pytest.importorskip("verl.utils.metric")
    Metric = verl_metric.Metric

    value_loss = Metric(aggregation="sum")
    value_loss.append(0.5)
    value_loss.append(0.7)
    pg_loss_a = Metric(aggregation="mean", value=0.4)
    pg_loss_b = Metric(aggregation="mean", value=0.6)
    peak_memory = Metric(aggregation="max", value=12.0)

    merged = _extract_worker_metrics(
        [
            {
                "metrics": {
                    "value/loss": [value_loss],
                    "actor/pg_loss": [pg_loss_a],
                    "loss": [0.3, 0.5],
                    "perf/max_memory_allocated_gb": [peak_memory],
                }
            },
            {"metrics": {"actor/pg_loss": [pg_loss_b], "loss": [0.1]}},
            None,
        ]
    )

    assert merged["value/loss"] == [pytest.approx(1.2)]
    assert merged["actor/pg_loss"] == [pytest.approx(0.4), pytest.approx(0.6)]
    assert merged["loss"] == [pytest.approx(0.4), pytest.approx(0.1)]
    assert merged["perf/max_memory_allocated_gb"] == [pytest.approx(12.0)]


def test_extract_worker_metrics_reads_tensordict_non_tensor_metrics() -> None:
    """verl FSDP update_actor returns a TensorDict whose metrics entry is non-tensor data."""
    verl_metric = pytest.importorskip("verl.utils.metric")
    verl_td = pytest.importorskip("verl.utils.tensordict_utils")
    Metric = verl_metric.Metric

    value_loss = Metric(aggregation="sum")
    value_loss.append(0.25)
    value_loss.append(0.75)
    output = verl_td.get_tensordict(
        {},
        non_tensor_dict={"metrics": {"value/loss": [value_loss], "actor/ppo_kl": [0.03]}},
    )

    merged = _extract_worker_metrics([output, None])

    assert merged["value/loss"] == [pytest.approx(1.0)]
    assert merged["actor/ppo_kl"] == [pytest.approx(0.03)]


def test_verl_fsdp_value_step_reduces_worker_metric_payloads(monkeypatch, tmp_path: Path) -> None:
    """The value step must surface reduced worker metrics instead of zeros."""
    verl_metric = pytest.importorskip("verl.utils.metric")
    patch_fake_dataproto(monkeypatch)
    training_config = TrainingConfig(
        backend="verl_ray",
        advantage_estimator="compaction_mc_value",
        value=CompactionValueConfig(enabled=True),
        minibatch_size=4,
    )
    training_config.verl.worker_backend = "verl_fsdp"

    value_loss = verl_metric.Metric(aggregation="sum")
    value_loss.append(0.4)
    pg_loss = verl_metric.Metric(aggregation="mean", value=0.2)

    class FakeMetricWorkerGroup:
        data_parallel_size = 1

        def evaluate_compaction_values(self, batch):
            return [0.625, 0.375], [0.47, 0.47]

        def update_actor(self, batch):
            # Mirror VerlFSDPWorkerGroup.update_actor: reduce the raw engine payload.
            return _extract_worker_metrics(
                {
                    "metrics": {
                        "loss": 0.6,
                        "actor/pg_loss": [pg_loss],
                        "value/loss": [value_loss],
                    }
                }
            )

    positive = sample("positive", 1.0, -0.5)
    positive.rollout_id = "q1:0"
    positive.state_prefix_length = 2
    negative = sample("negative", 0.0, -0.25)
    negative.rollout_id = "q1:1"
    negative.state_prefix_length = 1
    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.model_config = ModelConfig(model_path=str(tmp_path))
    trainer.training_config = training_config
    trainer.checkpoint_id = "step-00001"
    trainer._ray = None
    trainer._worker_group = FakeMetricWorkerGroup()
    trainer._owns_ray = False
    trainer._last_batch_meta = {}

    metrics = trainer.step({"q1": [positive, negative]})

    assert metrics.loss == pytest.approx(0.6)
    assert metrics.extra_metrics["value/loss"] == pytest.approx(0.4)
    assert metrics.extra_metrics["verl_fsdp/raw/value/loss"] == pytest.approx(0.4)
    assert metrics.extra_metrics["verl_fsdp/raw/actor/pg_loss"] == pytest.approx(0.2)


@pytest.mark.parametrize("minibatch_size,epochs", [(5, 1), (4, 1), (4, 3)])
def test_frozen_loss_is_independent_of_minibatch_count(monkeypatch, minibatch_size, epochs) -> None:
    import math

    patch_fake_dataproto(monkeypatch)
    config = TrainingConfig(
        backend="verl_ray", advantage_estimator="compaction_mc_value",
        value=CompactionValueConfig(enabled=True, loss_coefficient=0.7),
        minibatch_size=minibatch_size, update_epochs=epochs,
    )
    config.verl.worker_backend = "verl_fsdp"
    # Twenty states: four or five optimizer minibatches; uneven rollout lengths.
    samples = [sample(str(i), 1.0, -0.5) for i in range(20)]
    for i, state in enumerate(samples):
        state.rollout_id = "short" if i == 0 else "long"
        state.state_prefix_length = 1
    events = []

    class Worker:
        data_parallel_size = 1

        def evaluate_compaction_values(self, batch):
            events.append("eval")
            if len(events) == 1:
                return [0.5] * 20, [math.log(2)] * 20
            return [0.5] * 20, [0.2] + [0.8] * 19

        def update_actor(self, batch):
            events.append("update")
            assert batch.batch["advantages"].values().tolist() == [0.5] * 60
            count = 20 // minibatch_size
            return {"value/loss": math.log(2) / count, "value/weight_mass": 1 / count}

    trainer = VerlRayPolicyTrainer.__new__(VerlRayPolicyTrainer)
    trainer.training_config = config
    trainer.checkpoint_id = "test"
    trainer._worker_group = Worker()
    metrics = trainer._step_compaction_value_fsdp({"q1": samples})
    assert events == ["eval", "update", "eval"]
    extra = metrics.extra_metrics
    count = 20 // minibatch_size
    assert extra["value/eval_loss_before"] == pytest.approx(math.log(2))
    assert extra["value/eval_loss_after"] == pytest.approx(0.5)
    assert extra["value/eval_weight_sum"] == pytest.approx(1.0)
    assert extra["value/train_loss_contribution_mean"] == pytest.approx(math.log(2) / count)
    assert extra["value/train_weight_mass_mean"] == pytest.approx(1 / count)
    assert extra["value/expected_coefficient_per_minibatch"] == pytest.approx(0.7 / count)
    assert metrics.optimizer_step_count == count * epochs


def test_frozen_value_gather_orders_ranks_and_excludes_padding() -> None:
    from types import SimpleNamespace

    output = [
        {"sample_indices": torch.tensor([[2], [-1]]),
         "compaction_values": torch.tensor([[0.3], [99.0]]),
         "compaction_value_losses": torch.tensor([[0.7], [999.0]])},
        None,
        {"sample_indices": torch.tensor([[1], [0]]),
         "compaction_values": torch.tensor([[0.2], [0.1]]),
         "compaction_value_losses": torch.tensor([[0.8], [0.9]])},
    ]
    group = VerlFSDPWorkerGroup.__new__(VerlFSDPWorkerGroup)
    group.worker_group = SimpleNamespace(compute_compaction_values=lambda _: output)
    batch = SimpleNamespace(batch={}, meta_info={"sample_count": 3})
    values, losses = group.evaluate_compaction_values(batch)
    assert values == pytest.approx([0.1, 0.2, 0.3])
    assert losses == pytest.approx([0.9, 0.8, 0.7])
    # A missing trailing sample must not pass the old contiguous-index check.
    batch.meta_info["sample_count"] = 4
    with pytest.raises(RuntimeError, match="missing or invalid"):
        group.evaluate_compaction_values(batch)
    output[0]["sample_indices"][0, 0] = 1
    with pytest.raises(RuntimeError, match="duplicated"):
        group.evaluate_compaction_values(batch)
