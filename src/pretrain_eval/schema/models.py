from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OutputFormat = Literal["json", "yaml", "toml"]
SubjectKind = Literal["pretrained", "checkpoint"]
BackendType = Literal["hf_local", "openai_compat", "custom_ckpt", "mock"]
ApiMode = Literal["auto", "completions", "chat"]
TaskEngine = Literal["native_bpb", "lm_eval"]

_FORBIDDEN_SECRET_KEYS = {"api_key", "apikey", "secret", "access_token", "authorization", "password"}


def utc_now() -> datetime:
    return datetime.now(UTC)


class MetricValue(BaseModel):
    """Single scalar metric with optional uncertainty and directionality."""

    value: float
    stderr: float | None = None
    samples: int | None = None
    higher_is_better: bool = True
    unit: str | None = None

    @field_validator("value", "stderr")
    @classmethod
    def _reject_nan(cls, v: float | None) -> float | None:
        if v is not None and (v != v):  # NaN check
            raise ValueError("Metric value cannot be NaN")
        return v


class SubjectMeta(BaseModel):
    """Describes the evaluated pretrained base model or pretraining checkpoint."""

    kind: SubjectKind = "pretrained"
    name: str
    family: str | None = None
    run_id: str | None = None
    step: int | None = None
    tokens_seen: int | None = None
    flops: float | None = None
    num_params: int | None = None
    active_params: int | None = None
    tokenizer_id: str | None = None
    checkpoint_path: str | None = None

    @model_validator(mode="after")
    def _normalize_checkpoint(self) -> SubjectMeta:
        if self.kind == "checkpoint" and not self.run_id:
            self.run_id = self.name.split("@")[0]
        return self

    def effective_flops(self) -> float | None:
        if self.flops is not None:
            return self.flops
        params = self.active_params or self.num_params
        if params is not None and self.tokens_seen is not None:
            return 6.0 * float(params) * float(self.tokens_seen)
        return None


class RunMeta(BaseModel):
    """Optional shared metadata stored in results/runs/<run_id>/run.yaml (or .json/.toml)."""

    run_id: str
    family: str | None = None
    description: str = ""
    num_params: int | None = None
    active_params: int | None = None
    tokenizer_id: str | None = None
    architecture: str | None = None
    data_mix: str | None = None
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class BackendConfig(BaseModel):
    """Backend configuration saved alongside results. Never stores raw API keys."""

    type: BackendType
    model_ref: str
    base_url: str | None = None
    api_key_env: str | None = None
    api_mode: ApiMode = "auto"
    dtype: str | None = None
    device: str | None = None
    quantization: str | None = None
    loader_hook: str | None = None
    max_seq_len: int | None = None
    max_concurrent: int = 8
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("extra")
    @classmethod
    def _reject_secret_keys(cls, v: dict[str, Any]) -> dict[str, Any]:
        for k in v:
            if k.lower() in _FORBIDDEN_SECRET_KEYS:
                raise ValueError(
                    f"Do not store secret '{k}' in BackendConfig; use 'api_key_env' instead."
                )
        return v


class EvalConfigMeta(BaseModel):
    """Reproducibility and execution parameters for an evaluation run."""

    suite: str | None = None
    runner: str = "composite"
    runner_versions: dict[str, str] = Field(default_factory=dict)
    tasks: list[str] = Field(default_factory=list)
    num_fewshot: int | None = None
    limit: int | None = None
    batch_size: int | str | None = None
    seed: int | None = 42
    duration_seconds: float | None = None
    git_commit: str | None = None


class EvalResult(BaseModel):
    """Canonical eval result persisted as JSON, YAML, or TOML in the repository."""

    schema_version: str = "1.0"
    eval_id: str
    created_at: datetime = Field(default_factory=utc_now)
    subject: SubjectMeta
    backend: BackendConfig
    eval_config: EvalConfigMeta = Field(default_factory=EvalConfigMeta)
    metrics: dict[str, dict[str, MetricValue]] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""

    def get_metric(self, task: str, metric: str) -> MetricValue | None:
        task_metrics = self.metrics.get(task)
        if not task_metrics:
            return None
        return task_metrics.get(metric)


class IndexedEval(BaseModel):
    """In-memory wrapper combining a parsed EvalResult with its repo source file metadata."""

    result: EvalResult
    source_path: str
    source_format: OutputFormat
    mtime: float = 0.0
    run_meta: RunMeta | None = None


class ValidationIssue(BaseModel):
    path: str
    error: str


class SuiteTaskSpec(BaseModel):
    """One task entry inside a declarative benchmark suite."""

    name: str
    engine: TaskEngine
    description: str = ""
    requires_prompt_logprobs: bool = True
    # Native BPB options
    dataset_path: str | None = None
    hf_dataset: str | None = None
    hf_subset: str | None = None
    hf_split: str = "validation"
    text_field: str = "text"
    domain_field: str | None = "domain"
    domain_filter: str | None = None
    max_seq_len: int = 2048
    stride: int = 1024
    position_buckets: list[tuple[int, int]] = Field(
        default_factory=lambda: [(0, 512), (512, 2048), (2048, 8192)]
    )
    # lm-eval options
    lm_eval_task: str | None = None
    num_fewshot: int | None = None
    limit: int | None = None
    primary_metric: str | None = None


class SuiteConfig(BaseModel):
    """Declarative benchmark suite loaded from configs/suites/*.yaml|toml|json."""

    name: str
    title: str
    description: str = ""
    category: Literal["pretraining", "base_model", "bpb", "custom"] = "base_model"
    default_limit: int | None = None
    tasks: list[SuiteTaskSpec] = Field(default_factory=list)


class BackendPreset(BaseModel):
    """Saved backend connection template loaded from configs/backends/*.yaml."""

    id: str
    label: str
    description: str = ""
    type: BackendType
    base_url: str | None = None
    api_key_env: str | None = None
    api_mode: ApiMode = "auto"
    default_model_ref: str = ""
    dtype: str | None = None


class BackendCapabilities(BaseModel):
    supports_generate: bool = True
    supports_prompt_logprobs: bool = False
    supports_loglikelihood_rolling: bool = False
    supports_local_tokenizer: bool = False
    available_models: list[str] = Field(default_factory=list)
    notes: str = ""


class ProbeRequest(BaseModel):
    backend: BackendConfig
    ephemeral_api_key: str | None = None


class ProbeResponse(BaseModel):
    ok: bool
    latency_ms: float | None = None
    capabilities: BackendCapabilities
    error: str | None = None


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class JobRequest(BaseModel):
    """Payload to launch an evaluation run from the web UI or CLI."""

    model_config = ConfigDict(extra="ignore")

    subject: SubjectMeta
    backend: BackendConfig
    suite: str | None = None
    tasks: list[SuiteTaskSpec] = Field(default_factory=list)
    limit: int | None = None
    num_fewshot: int | None = None
    batch_size: int | str | None = "auto"
    seed: int = 42
    output_format: OutputFormat = "json"
    cuda_visible_devices: str | None = None
    save_samples: bool = True
    use_lm_eval_native_driver: bool = False
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    # Ephemeral secret passed only in child process environment, never persisted!
    ephemeral_api_key: str | None = None


class CheckpointCandidate(BaseModel):
    path: str
    name: str
    step: int | None = None
    tokens_seen: int | None = None
    already_evaluated: bool = False
    existing_eval_id: str | None = None


class SweepRequest(BaseModel):
    """Sweep a directory of checkpoints and enqueue unevaluated steps."""

    directory: str
    glob_pattern: str = "step_*"
    run_id: str
    family: str | None = None
    num_params: int | None = None
    active_params: int | None = None
    tokens_per_step: int | None = None
    tokenizer_id: str | None = None
    backend_template: BackendConfig
    suite: str | None = None
    tasks: list[SuiteTaskSpec] = Field(default_factory=list)
    limit: int | None = None
    num_fewshot: int | None = None
    batch_size: int | str | None = "auto"
    output_format: OutputFormat = "json"
    cuda_visible_devices: str | None = None
    skip_existing: bool = True
    selected_paths: list[str] | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    ephemeral_api_key: str | None = None


class JobRecord(BaseModel):
    """Live runtime state of an evaluation job (kept in memory / .eval_cache, NOT in git)."""

    job_id: str
    status: JobStatus = JobStatus.QUEUED
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    subject: SubjectMeta
    backend: BackendConfig
    suite: str | None = None
    task_names: list[str] = Field(default_factory=list)
    output_format: OutputFormat = "json"
    cuda_visible_devices: str | None = None
    progress: float = 0.0
    current_task: str | None = None
    current_detail: str = ""
    result_eval_id: str | None = None
    result_path: str | None = None
    error: str | None = None
    log_tail: list[str] = Field(default_factory=list)
