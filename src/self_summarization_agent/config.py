from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, ClassVar

import yaml

from .chat_template import INITIAL_TEMPLATE_PATH, RETIRED_TEMPLATE_PATH
from .rewards import BINARY_REWARD, VOLUNTARY_STOPPING, reward_bounds


DEFAULT_TASK_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query:"
)


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    seed: int
    output_root: str
    bc_plus_root: str = ""


@dataclass(slots=True)
class BenchmarkConfig:
    name: str = "browsecomp"
    reward_profile: str = BINARY_REWARD
    train_manifest_path: str | None = None
    eval_manifest_path: str | None = None
    dataset: str = "terminal-bench@2.0"
    task_paths: list[str] = field(default_factory=list)
    train_task_paths: list[str] = field(default_factory=list)
    task_names: list[str] = field(default_factory=list)
    dataset_revision: str | None = None
    environment: str = "docker"
    image_profile: str = "text-only"
    vision_model_path: str | None = None
    vision_device: str = "cpu"
    vision_max_tokens: int = 2048
    max_output_chars: int = 30000
    agent_timeout_seconds: float | None = None
    allow_benchmark_training: bool = False
    prepared_task_root: str | None = None

    def __post_init__(self) -> None:
        if self.name not in {"browsecomp", "terminal-bench", "swe-dev"}:
            raise ValueError("benchmark.name must be browsecomp, terminal-bench or swe-dev")
        reward_bounds(self.reward_profile)
        if self.environment == "local-tmux" and (self.name, self.dataset) != ("swe-dev", "compactionrl-swe-dev"):
            raise ValueError("local-tmux requires the SWE-Dev CompactionRL reference dataset")
        if self.name == "swe-dev":
            if self.dataset == "compactionrl-swe-dev":
                if not self.train_manifest_path or not self.prepared_task_root or self.environment not in {"docker", "local-tmux"}:
                    raise ValueError("CompactionRL requires its train ID manifest, prepared_task_root and a Docker or local-tmux environment")
                if self.eval_manifest_path:
                    raise ValueError("CompactionRL training IDs have no eval split; use a separate eval config")
            elif not self.train_manifest_path or not self.eval_manifest_path or not self.dataset_revision:
                raise ValueError("SWE-Dev requires train/eval manifests and dataset_revision")
            if self.task_paths or self.train_task_paths or self.task_names or self.allow_benchmark_training:
                raise ValueError("SWE task selection uses explicit manifests only")
            if self.image_profile != "text-only" or self.environment not in {"docker", "local-fixture", "local-tmux"}:
                raise ValueError("SWE supports text-only Docker or deterministic local fixtures")
        if self.image_profile not in {"text-only", "local-vision"}:
            raise ValueError("benchmark.image_profile must be text-only or local-vision")
        if self.image_profile == "local-vision" and not self.vision_model_path:
            raise ValueError("local-vision requires benchmark.vision_model_path")
        if self.max_output_chars < 1 or self.vision_max_tokens < 1:
            raise ValueError("Benchmark output limits must be positive")


@dataclass(slots=True)
class DatasetConfig:
    decrypted_path: str | None = None
    queries_tsv_path: str | None = None
    offset: int = 0
    limit: int | None = None
    shuffle: bool = False
    train_limit: int | None = None
    eval_limit: int = 0
    # BrowseComp train/eval membership is independent of experiment/rollout seeds.
    split_seed: int = 0

    def __post_init__(self) -> None:
        if type(self.split_seed) is not int:
            raise ValueError("dataset.split_seed must be an integer")


@dataclass(slots=True)
class RetrievalConfig:
    backend: str = "faiss"
    top_k: int = 5
    snippet_max_tokens: int | None = 512
    document_max_tokens: int | None = 8192
    snippet_tokenizer_path: str | None = None
    persistent_worker: bool = False
    worker_startup_timeout_seconds: int = 600
    search_max_batch_size: int | None = None
    gpu_ids: list[int] = field(default_factory=list)
    index_path: str = ""
    model_name: str | None = None
    normalize: bool = False
    pooling: str = "eos"
    torch_dtype: str = "float16"
    dataset_name: str = "Tevatron/browsecomp-plus-corpus"
    task_prefix: str = DEFAULT_TASK_PREFIX
    max_length: int = 8192


OFFLINE_VLLM_BACKENDS = frozenset({"vllm", "vllm_offline"})
VLLM_SERVER_BACKENDS = frozenset({"openai", "openai_compatible", "openai-compatible"})


def _validate_generation_backend(backend: str, field_name: str) -> None:
    if not isinstance(backend, str) or backend.lower() not in OFFLINE_VLLM_BACKENDS | VLLM_SERVER_BACKENDS:
        raise ValueError(f"Unsupported {field_name}: {backend!r}. Use vllm_offline or openai_compatible for vLLM serving.")


@dataclass(slots=True)
class ModelConfig:
    backend: str = "vllm_offline"
    model_path: str = ""
    judge_model_path: str | None = None
    dtype: str = "auto"
    device_map: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    tensor_parallel_size: int = 1
    attention_backend: str | None = None
    max_model_len: int | None = None
    trust_remote_code: bool = False
    enable_thinking: bool = True
    chat_template_path: str | None = None
    language_model_only: bool = False
    enable_prefix_caching: bool = False
    api_base_url: str | None = None
    api_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_timeout_seconds: float = 600.0
    api_max_retries: int = 2
    api_max_concurrency: int = 32
    api_extra_body: dict[str, Any] = field(default_factory=dict)
    require_exact_token_ids: bool = True
    # Optional vLLM memory fraction; None keeps the engine default.
    gpu_memory_utilization: float | None = None

    def __post_init__(self) -> None:
        _validate_generation_backend(self.backend, "model.backend")
        # Saved collection configs may still name the retired bundled file.
        if self.chat_template_path == RETIRED_TEMPLATE_PATH:
            self.chat_template_path = INITIAL_TEMPLATE_PATH


@dataclass(slots=True)
class RolloutConfig:
    backend: str = "vllm_offline"
    gpu_ids: list[int] = field(default_factory=lambda: [2, 3])
    tensor_parallel_size: int = 2
    attention_backend: str | None = None
    max_model_len: int | None = None
    enable_prefix_caching: bool = True
    completion_driven: bool = False
    completion_window_ms: int = 25
    overlap_retrieval: bool = False
    balance_cache_misses: bool = False
    cache_gpu_ids: list[int] = field(default_factory=lambda: [0])
    max_concurrent_episodes: int = 32
    # Judge completed raw rows concurrently with policy collection. Both the
    # standalone collector and the merged path honor this; merged overlap
    # requires the judge and policy engines to coexist in GPU memory
    # (disjoint judge/rollout gpu_ids or reduced gpu_memory_utilization).
    # Off by default so a missing key never changes GPU scheduling.
    overlap_judge: bool = False
    overlap_queue_max_batches: int = 8
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    do_sample: bool | None = None
    sampling_seed: int | None = None
    # Backend sampling options shared by training and evaluation unless overridden.
    extra_sampling_params: dict[str, Any] = field(default_factory=dict)
    api_base_url: str | None = None
    api_model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_timeout_seconds: float = 600.0
    api_max_retries: int = 2
    api_extra_body: dict[str, Any] = field(default_factory=dict)
    require_exact_token_ids: bool = True
    browsecomp_native_tools: bool = False
    # Per-split timeout for the collection subprocess inside merged_collect.
    # None = no limit (relies on the outer phase_timeout_seconds).
    per_split_collection_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.sampling_seed is not None and (
                isinstance(self.sampling_seed, bool) or not isinstance(self.sampling_seed, int)
                or not 0 <= self.sampling_seed < 2**32 or self.backend != "vllm_offline"):
            raise ValueError("rollout.sampling_seed requires vllm_offline and an integer in [0, 2**32)")
        _validate_generation_backend(self.backend, "rollout.backend")
        for name in ("overlap_retrieval", "balance_cache_misses"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"rollout.{name} must be boolean")
        if self.overlap_retrieval and not self.completion_driven:
            raise ValueError("rollout.overlap_retrieval requires completion_driven")
        if type(self.completion_window_ms) is not int or self.completion_window_ms < 0:
            raise ValueError("rollout.completion_window_ms must be a nonnegative integer")
        if self.completion_driven and self.backend not in OFFLINE_VLLM_BACKENDS:
            raise ValueError("rollout.completion_driven requires an offline vLLM backend")
        if (not self.cache_gpu_ids or any(type(i) is not int or i < 0 for i in self.cache_gpu_ids)
                or len(set(self.cache_gpu_ids)) != len(self.cache_gpu_ids)):
            raise ValueError("rollout.cache_gpu_ids requires distinct nonnegative GPU IDs")
        if self.max_concurrent_episodes < 1:
            raise ValueError("rollout.max_concurrent_episodes must be at least 1")
        if self.overlap_queue_max_batches < 1:
            raise ValueError("rollout.overlap_queue_max_batches must be at least 1")


@dataclass(slots=True)
class RuntimeConfig:
    context_threshold_tokens: int = 24000
    max_context_tokens: int = 32768
    max_summary_tokens: int = 2048
    tool_budget: int = 16
    generated_token_budget: int | None = None
    phase_timeout_seconds: int | None = None
    # Optional training-only wall-clock limit. When unset, the general phase
    # timeout remains authoritative for backward compatibility.
    train_update_timeout_seconds: int | None = None
    tool_execution_timeout_seconds: float = 600
    # A nonnegative limit replaces tool/token budgets.
    max_compactions: int | None = None
    force_answer_at_compaction_limit: bool = False


def runtime_config_identity(config: RuntimeConfig) -> dict[str, Any]:
    """Omit inactive compaction options to preserve existing artifact identities."""
    identity = asdict(config)
    if identity.get("max_compactions") is None:
        identity.pop("max_compactions", None)
    if "max_compactions" not in identity or not identity.get("force_answer_at_compaction_limit"):
        identity.pop("force_answer_at_compaction_limit", None)
    return identity


@dataclass(slots=True)
class CollectionConfig:
    train_task_count: int | None = None
    eval_task_count: int | None = None


@dataclass(slots=True)
class EvaluationConfig:
    samples_per_task: int = 1
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    do_sample: bool | None = None
    extra_sampling_params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class JudgeConfig:
    enabled: bool = True
    backend: str | None = None
    model_path: str | None = None
    gpu_ids: list[int] = field(default_factory=list)
    tensor_parallel_size: int | None = None
    attention_backend: str | None = None
    max_model_len: int | None = None
    # vLLM gpu_memory_utilization for the judge engine only.  None inherits
    # model.gpu_memory_utilization.  Set this below model's value when the
    # judge shares a device with the retrieval worker (overlap judging), so
    # vLLM sizes its KV budget around the retrieval footprint at init.
    gpu_memory_utilization: float | None = None
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False
    batch_size: int = 32
    batch_wait_ms: int = 25
    batch_timeout_seconds: float = 600

    def __post_init__(self) -> None:
        if self.backend is not None:
            _validate_generation_backend(self.backend, "judge.backend")
        if self.batch_size < 1:
            raise ValueError("judge.batch_size must be at least 1")
        if self.batch_wait_ms < 0:
            raise ValueError("judge.batch_wait_ms cannot be negative")
        if self.batch_timeout_seconds < 0:
            raise ValueError("judge.batch_timeout_seconds cannot be negative")


@dataclass(slots=True)
class VerlFSDPConfig:
    strategy: str = "fsdp"
    ppo_micro_batch_size_per_gpu: int = 1
    ppo_max_token_len_per_gpu: int | None = None
    log_prob_micro_batch_size_per_gpu: int = 1
    log_prob_max_token_len_per_gpu: int | None = None
    use_dynamic_bsz: bool = False
    use_remove_padding: bool = True
    use_torch_compile: bool = True
    ulysses_sequence_parallel_size: int = 1
    forward_prefetch: bool = False
    param_offload: bool = False
    optimizer_offload: bool = False
    fsdp_size: int = -1
    save_hf_model: bool = True
    sparse_policy_head: bool = False
    zero_advantage_forward_only: bool = False
    reuse_interval_boundaries: bool = False

    def __post_init__(self):
        if type(self.reuse_interval_boundaries) is not bool:
            raise ValueError("training.verl.fsdp.reuse_interval_boundaries must be boolean")


@dataclass(slots=True)
class VerlRayConfig:
    address: str | None = None
    namespace: str = "self-summarization-agent"
    num_cpus: int | None = None
    num_gpus_per_worker: float | None = None
    runtime_env: dict[str, Any] = field(default_factory=dict)
    worker_backend: str = "verl_fsdp"
    fsdp: VerlFSDPConfig = field(default_factory=VerlFSDPConfig)
    ignore_reinit_error: bool = True
    log_to_driver: bool = True
    shutdown_ray: bool = True

    def __post_init__(self) -> None:
        if self.worker_backend != "verl_fsdp":
            raise ValueError(f"training.verl.worker_backend must be 'verl_fsdp', got {self.worker_backend!r}")


@dataclass(slots=True)
class CompactionValueConfig:
    expected_anchor: ClassVar[str] = "first_generation_prompt_end"
    reward_profile: str = BINARY_REWARD
    enabled: bool = False
    num_bins: int = 2
    baseline_timing: str = "post_fit"
    gae_lambda: float = 0.95
    architecture: str = "shared"
    model_path: str | None = None
    learning_rate: float = 1e-5
    fitting_epochs: int = 3
    rollout_minibatch_size: int = 32
    prefix_microbatch_size: int = 1
    eval_prefix_microbatch_size: int | None = None
    max_prefix_tokens_per_batch: int | None = None
    length_bucketing: bool = True
    activation_checkpointing: bool | None = None
    eval_before_fit: bool = False
    eval_every_n_epochs: int = 0
    evalset_interval: int = 5
    diagnostics_interval: int = 5
    progress_interval_seconds: float = 30.0
    max_grad_norm: float = 1.0
    gpu_id: int = 0
    gpu_ids: list[int] = field(default_factory=list)
    seed: int = 0
    loss_coefficient: float = 0.5
    head_learning_rate: float | None = None
    zero_initialize_head: bool = True
    state_anchor: str = "first_generation_prompt_end"

    @property
    def separate(self) -> bool:
        return self.enabled and self.architecture == "separate"

    @property
    def shared(self) -> bool:
        return self.enabled and self.architecture == "shared"

    def __post_init__(self) -> None:
        reward_bounds(self.reward_profile)
        if isinstance(self.num_bins, bool) or not isinstance(self.num_bins, int) or self.num_bins < 2:
            raise ValueError("training.value.num_bins must be an integer >= 2")
        if self.baseline_timing not in {"pre_fit", "pre_final_epoch", "post_fit"}:
            raise ValueError("training.value.baseline_timing must be pre_fit, pre_final_epoch or post_fit")
        if (isinstance(self.gae_lambda, bool) or not isinstance(self.gae_lambda, (float, int))
                or not math.isfinite(self.gae_lambda) or not 0 <= self.gae_lambda <= 1):
            raise ValueError("training.value.gae_lambda must be finite and in [0, 1]")
        if self.architecture != "separate" and (self.num_bins != 2 or self.baseline_timing != "post_fit"):
            raise ValueError("Categorical bins and baseline timing overrides require a separate critic")
        if self.architecture not in {"shared", "separate"}:
            raise ValueError("training.value.architecture must be shared or separate")
        if (not isinstance(self.gpu_ids, list)
                or any(type(i) is not int or i < 0 for i in self.gpu_ids)
                or len(set(self.gpu_ids)) != len(self.gpu_ids)):
            raise ValueError("training.value.gpu_ids must contain unique nonnegative GPU IDs")
        if self.gpu_ids and not self.separate:
            raise ValueError("training.value.gpu_ids requires a separate critic")
        if self.architecture == "separate":
            if not self.enabled or not self.model_path:
                raise ValueError("Separate critic requires value.enabled and value.model_path")
            if self.loss_coefficient != 0.5:
                raise ValueError("training.value.loss_coefficient is shared-mode-only")
            for name in ("fitting_epochs", "rollout_minibatch_size", "prefix_microbatch_size"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"training.value.{name} must be a positive integer")
            for name in ("learning_rate", "max_grad_norm"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"training.value.{name} must be finite and positive")
            for name in ("eval_prefix_microbatch_size", "max_prefix_tokens_per_batch"):
                value = getattr(self, name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                    raise ValueError(f"training.value.{name} must be a positive integer or null")
            for name in ("length_bucketing", "eval_before_fit"):
                if not isinstance(getattr(self, name), bool):
                    raise ValueError(f"training.value.{name} must be a boolean")
            if self.activation_checkpointing is not None and not isinstance(self.activation_checkpointing, bool):
                raise ValueError("training.value.activation_checkpointing must be a boolean or null")
            if (isinstance(self.progress_interval_seconds, bool)
                    or not isinstance(self.progress_interval_seconds, (int, float))
                    or not math.isfinite(self.progress_interval_seconds) or self.progress_interval_seconds <= 0):
                raise ValueError("training.value.progress_interval_seconds must be finite and positive")
            for name in ("gpu_id", "seed", "eval_every_n_epochs", "evalset_interval", "diagnostics_interval"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"training.value.{name} must be a nonnegative integer")
        if not isinstance(self.enabled, bool):
            raise ValueError("training.value.enabled must be a boolean")
        if not isinstance(self.zero_initialize_head, bool):
            raise ValueError("training.value.zero_initialize_head must be a boolean")
        if (
            not isinstance(self.loss_coefficient, (int, float))
            or isinstance(self.loss_coefficient, bool)
            or not math.isfinite(float(self.loss_coefficient))
            or self.loss_coefficient < 0
        ):
            raise ValueError("training.value.loss_coefficient must be finite and non-negative")
        if self.head_learning_rate is not None and (
            not isinstance(self.head_learning_rate, (int, float))
            or isinstance(self.head_learning_rate, bool)
            or not math.isfinite(float(self.head_learning_rate))
            or self.head_learning_rate <= 0
        ):
            raise ValueError("training.value.head_learning_rate must be finite and positive")
        if self.state_anchor != self.expected_anchor:
            raise ValueError(f"training.value.state_anchor must be {self.expected_anchor!r}")


@dataclass(slots=True)
class HierarchicalValueConfig(CompactionValueConfig):
    expected_anchor: ClassVar[str] = "generation_prompt_end"
    state_anchor: str = "generation_prompt_end"
    baseline_timing: str = "pre_fit"
    gae_lambda: float = 0.90  # Research-turn trace.
    summary_gae_lambda: float = 1.0
    batch_decision_transfers: bool = False

    def __post_init__(self):
        CompactionValueConfig.__post_init__(self)
        if type(self.batch_decision_transfers) is not bool:
            raise ValueError("training.value.batch_decision_transfers must be boolean")
        if not self.separate or self.baseline_timing != "pre_fit":
            raise ValueError("Hierarchical GAE requires a separate pre_fit critic")
        if type(self.summary_gae_lambda) not in (int, float) or not 0 <= self.summary_gae_lambda <= 1:
            raise ValueError("training.value.summary_gae_lambda must be finite and in [0, 1]")


@dataclass(slots=True)
class ValuePretrainingConfig:
    enabled: bool = False
    task_count: int = 50
    samples_per_task: int = 4
    validation_task_count: int = 10
    seed: int = 0
    max_epochs: int = 20
    patience: int = 5
    min_delta: float = 0.0
    learning_rate: float = 1e-5
    head_learning_rate: float = 1e-4
    reuse_rollouts_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("training.value_pretraining.enabled must be a boolean")
        for name in ("task_count", "samples_per_task", "validation_task_count", "max_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"training.value_pretraining.{name} must be a positive integer")
        if self.validation_task_count >= self.task_count:
            raise ValueError("Value pretraining requires validation_task_count < task_count")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("training.value_pretraining.seed must be a nonnegative integer")
        for name in ("learning_rate", "head_learning_rate", "min_delta"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or (value < 0 if name == "min_delta" else value <= 0)):
                raise ValueError(f"Invalid training.value_pretraining.{name}")
        if self.reuse_rollouts_path is not None and (
                not isinstance(self.reuse_rollouts_path, str) or not self.reuse_rollouts_path.strip()):
            raise ValueError("training.value_pretraining.reuse_rollouts_path must be a nonempty path or null")


@dataclass(slots=True)
class TrainingConfig:
    backend: str = "verl_ray"
    gpu_ids: list[int] = field(default_factory=list)
    fsdp_version: int | None = None
    context_parallel_size: int = 1
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    activation_checkpointing: bool = False
    max_sequence_length: int | None = None
    epochs: int | None = None
    steps: int = 1
    batch_size: int = 1
    group_size: int = 2
    rollout_query_count: int | None = None
    update_epochs: int = 1
    minibatch_size: int | None = None
    clip_range: float = 0.2
    target_kl: float | None = None
    gradient_accumulation_microbatch_size: int = 1
    learning_rate: float = 1e-6
    checkpoint_interval: int = 100
    eval_interval: int = 0
    max_grad_norm: float = 1.0
    train_compaction_tokens: bool = True
    advantage_estimator: str = "group_relative"
    frozen_segment_critic: str | None = None
    segment_correction_rms_ratio: float = 0.0
    value: CompactionValueConfig = field(default_factory=CompactionValueConfig)
    # Keep this outside value: historical target files fingerprint that dataclass.
    value_pretraining: ValuePretrainingConfig = field(default_factory=ValuePretrainingConfig)
    verl: VerlRayConfig = field(default_factory=VerlRayConfig)
    # SWE-Dev resumes actor optimizer state across rollout iterations.
    persist_actor_optimizer: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.backend != "verl_ray":
            raise ValueError(f"training.backend must be 'verl_ray', got {self.backend!r}")
        if self.value_pretraining.enabled and not self.value.separate:
            raise ValueError("Value pretraining requires an enabled separate critic")
        if self.value.separate and not self.train_compaction_tokens:
            raise ValueError("Separate MC preset requires all assistant tokens, including compactions")
        ratio = self.segment_correction_rms_ratio
        if not math.isfinite(ratio) or ratio < 0:
            raise ValueError("segment_correction_rms_ratio must be finite and nonnegative")
        if ratio and (self.advantage_estimator != "group_relative" or not self.frozen_segment_critic):
            raise ValueError("A segment correction requires GRPO and a frozen_segment_critic")
        supported = {"group_relative", "compaction_mc_value", "compaction_gae_value", "token_mc_value", "hierarchical_gae_value"}
        if self.advantage_estimator not in supported:
            raise ValueError(
                f"training.advantage_estimator must be one of {sorted(supported)}, "
                f"got {self.advantage_estimator!r}"
            )
        if self.advantage_estimator == "hierarchical_gae_value" and not isinstance(self.value, HierarchicalValueConfig):
            raise ValueError("Hierarchical GAE requires hierarchical value settings")
        if self.value.enabled != (self.advantage_estimator != "group_relative"):
            raise ValueError(
                "training.value.enabled must be true exactly when "
                "training.advantage_estimator uses a value critic"
            )
        if self.advantage_estimator == "token_mc_value" and (
            not self.value.separate or self.value.num_bins != 2
            or self.value.baseline_timing != "pre_fit"
        ):
            raise ValueError("Token MC requires a separate two-bin pre_fit critic")
        if self.advantage_estimator == "compaction_gae_value" and (
            not self.value.separate or self.value.baseline_timing not in {"pre_fit", "pre_final_epoch"}
        ):
            raise ValueError("Segment GAE requires a separate critic with pre_fit or pre_final_epoch baseline timing")


@dataclass(slots=True)
class RunConfig:
    experiment: ExperimentConfig
    dataset: DatasetConfig
    retrieval: RetrievalConfig
    model: ModelConfig
    runtime: RuntimeConfig
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)


@dataclass(slots=True)
class TrainConfig:
    experiment: ExperimentConfig
    dataset: DatasetConfig
    retrieval: RetrievalConfig
    model: ModelConfig
    runtime: RuntimeConfig
    judge: JudgeConfig
    training: TrainingConfig
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self):
        if self.rollout.browsecomp_native_tools and (
            self.benchmark.name != "browsecomp"
            or self.rollout.backend not in OFFLINE_VLLM_BACKENDS
            or not self.rollout.require_exact_token_ids
        ):
            raise ValueError("rollout.browsecomp_native_tools requires BrowseComp and exact offline vLLM collection")
        if self.training.advantage_estimator == "hierarchical_gae_value" and not self.rollout.require_exact_token_ids:
            raise ValueError("Hierarchical GAE requires exact collection IDs")
        if self.training.advantage_estimator == "token_mc_value" and (
            self.benchmark.name != "browsecomp" or not self.rollout.require_exact_token_ids
        ):
            raise ValueError("Token MC requires BrowseComp and exact collection IDs")
        if self.training.value.reward_profile != self.benchmark.reward_profile:
            raise ValueError("Benchmark and value reward profiles disagree")
        if self.benchmark.reward_profile == VOLUNTARY_STOPPING:
            if self.benchmark.name != "browsecomp" or self.training.advantage_estimator == "token_mc_value":
                raise ValueError("voluntary_stopping supports BrowseComp GRPO and interval value training")
            if self.runtime.max_compactions is None or not self.runtime.force_answer_at_compaction_limit:
                raise ValueError("voluntary_stopping requires runtime.max_compactions and runtime.force_answer_at_compaction_limit")
        self.training.persist_actor_optimizer = self.benchmark.name == "swe-dev"
        if self.benchmark.name == "swe-dev":
            if not self.training.train_compaction_tokens or not self.rollout.require_exact_token_ids:
                raise ValueError("SWE requires exact IDs and trainable summary tokens")
            if self.training.value_pretraining.enabled:
                raise ValueError("Value pretraining currently supports BrowseComp only")


def _parse_override_value(raw_value: str) -> Any:
    lowered = raw_value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return raw_value


def apply_overrides(raw_config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    updated = dict(raw_config)
    for dotted_key, value in overrides.items():
        cursor = updated
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            next_value = cursor.get(part)
            if not isinstance(next_value, dict):
                next_value = {}
                cursor[part] = next_value
            cursor = next_value
        cursor[parts[-1]] = value
    return updated


def parse_cli_overrides(override_items: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for item in override_items:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw_value = item.split("=", 1)
        overrides[key] = _parse_override_value(raw_value)
    return overrides


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Top-level config must be a mapping, got {type(loaded).__name__}")
    return loaded


def _require_section(raw: dict[str, Any], section: str) -> dict[str, Any]:
    value = raw.get(section, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{section}' must be a mapping")
    return value


def load_run_config(path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    raw = _load_yaml(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    return RunConfig(
        experiment=ExperimentConfig(**_require_section(raw, "experiment")),
        dataset=DatasetConfig(**_require_section(raw, "dataset")),
        retrieval=RetrievalConfig(**_require_section(raw, "retrieval")),
        model=ModelConfig(**_require_section(raw, "model")),
        runtime=RuntimeConfig(**_require_section(raw, "runtime")),
        rollout=RolloutConfig(**_require_section(raw, "rollout")),
        benchmark=BenchmarkConfig(**_require_section(raw, "benchmark")),
    )


def _load_training_config(raw: dict[str, Any]) -> TrainingConfig:
    training_section = dict(_require_section(raw, "training"))
    value_section = training_section.pop("value", {})
    if not isinstance(value_section, dict):
        raise ValueError("Config section 'training.value' must be a mapping")
    value_section = {"reward_profile": _require_section(raw, "benchmark").get("reward_profile", BINARY_REWARD), **value_section}
    pretraining_section = training_section.pop("value_pretraining", {})
    if not isinstance(pretraining_section, dict):
        raise ValueError("Config section 'training.value_pretraining' must be a mapping")
    verl_section = training_section.pop("verl", {})
    if not isinstance(verl_section, dict):
        raise ValueError("Config section 'training.verl' must be a mapping")
    verl_section = dict(verl_section)
    fsdp_section = verl_section.pop("fsdp", {})
    if not isinstance(fsdp_section, dict):
        raise ValueError("Config section 'training.verl.fsdp' must be a mapping")
    value_type = (HierarchicalValueConfig if training_section.get("advantage_estimator") == "hierarchical_gae_value"
                  else CompactionValueConfig)
    return TrainingConfig(
        **training_section,
        value=value_type(**value_section),
        value_pretraining=ValuePretrainingConfig(**pretraining_section),
        verl=VerlRayConfig(**verl_section, fsdp=VerlFSDPConfig(**fsdp_section)),
    )


def _validate_exact_token_sequence_ceiling(
    training: TrainingConfig,
    rollout: RolloutConfig,
    runtime: RuntimeConfig,
) -> None:
    if not rollout.require_exact_token_ids or training.max_sequence_length is None:
        return
    # Exact-token (TITO) collection clamps max_new_tokens to the remaining room
    # (runtime.py::_token_input), so finalized intervals can reach
    # min(runtime.max_context_tokens, rollout.max_model_len). A training cap
    # below that ceiling fails hours into training instead of at launch.
    ceiling = runtime.max_context_tokens
    if rollout.max_model_len is not None:
        ceiling = min(ceiling, rollout.max_model_len)
    if training.max_sequence_length < ceiling:
        raise ValueError(
            "training.max_sequence_length "
            f"({training.max_sequence_length}) is below the exact-token rollout ceiling "
            f"min(runtime.max_context_tokens, rollout.max_model_len) = {ceiling}; "
            "interval prefixes are never left-truncated, so any legal interval near the "
            "ceiling would fail closed in the trainer. Raise training.max_sequence_length "
            "to at least the rollout ceiling."
        )


def load_train_config(path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
    raw = _load_yaml(path)
    if overrides:
        raw = apply_overrides(raw, overrides)
    training = _load_training_config(raw)
    if training.value_pretraining.enabled and raw.get("benchmark", {}).get("name", "browsecomp") != "browsecomp":
        raise ValueError("Value pretraining currently supports BrowseComp only")
    runtime = RuntimeConfig(**_require_section(raw, "runtime"))
    rollout = RolloutConfig(**_require_section(raw, "rollout"))
    _validate_exact_token_sequence_ceiling(training, rollout, runtime)
    return TrainConfig(
        experiment=ExperimentConfig(**_require_section(raw, "experiment")),
        dataset=DatasetConfig(**_require_section(raw, "dataset")),
        retrieval=RetrievalConfig(**_require_section(raw, "retrieval")),
        model=ModelConfig(**_require_section(raw, "model")),
        runtime=runtime,
        judge=JudgeConfig(**_require_section(raw, "judge")),
        training=training,
        collection=CollectionConfig(**_require_section(raw, "collection")),
        rollout=rollout,
        evaluation=EvaluationConfig(**_require_section(raw, "evaluation")),
        benchmark=BenchmarkConfig(**_require_section(raw, "benchmark")),
    )


def config_to_dict(config: RunConfig | TrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    if isinstance(config, TrainConfig):
        raw["training"].pop("persist_actor_optimizer")
    return raw


def _voluntary_stopping_eval(config: TrainConfig, split: str) -> bool:
    return split == "eval" and config.benchmark.reward_profile == VOLUNTARY_STOPPING


def resolved_rollout_runtime(config: TrainConfig, *, split: str) -> RuntimeConfig:
    if _voluntary_stopping_eval(config, split):
        return replace(config.runtime, force_answer_at_compaction_limit=False)
    return config.runtime


def resolved_rollout_sampling_profile(config: TrainConfig, *, split: str) -> dict[str, Any]:
    if split not in {"train", "eval"}:
        raise ValueError(f"Unsupported rollout split: {split}")

    profile = {
        "max_new_tokens": (
            config.rollout.max_new_tokens
            if config.rollout.max_new_tokens is not None
            else config.model.max_new_tokens
        ),
        "temperature": (
            config.rollout.temperature
            if config.rollout.temperature is not None
            else config.model.temperature
        ),
        "top_p": config.rollout.top_p if config.rollout.top_p is not None else config.model.top_p,
        "do_sample": (
            config.rollout.do_sample
            if config.rollout.do_sample is not None
            else config.model.do_sample
        ),
        "api_extra_body": dict(config.rollout.api_extra_body),
        "extra_sampling_params": dict(config.rollout.extra_sampling_params),
    }
    if split == "train" and getattr(config.rollout, "sampling_seed", None) is not None:
        profile["engine_seed"] = config.rollout.sampling_seed
    if split == "eval":
        # Resume checks use this profile to identify compatible eval rows and metrics.
        if _voluntary_stopping_eval(config, split):
            profile["force_answer_at_compaction_limit"] = False
        evaluation = config.evaluation
        for key in ("max_new_tokens", "temperature", "top_p", "do_sample"):
            value = getattr(evaluation, key)
            if value is not None:
                profile[key] = value
        profile["extra_sampling_params"].update(evaluation.extra_sampling_params)
    return profile


def sampling_profile_id(profile: dict[str, Any]) -> str:
    canonical = json.dumps(profile, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
