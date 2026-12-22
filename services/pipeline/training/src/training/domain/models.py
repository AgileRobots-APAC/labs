from __future__ import annotations

import enum
from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from .trackio_project import trackio_project

SHA256_DIGEST = r"^sha256:[0-9a-f]{64}$"


# Validation context for records already on disk: cross-field hyperparameter rules apply to new submissions only,
# so a job saved before a rule existed stays listed with the settings it actually ran with
STORED_RECORD_CONTEXT = {"stored_record": True}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoredDatasetRef(StrictModel):
    type: Literal["stored"] = "stored"
    uri: str
    # None only in a SubmitJob that pins nothing; JobSpec requires it
    manifest_digest: str | None = Field(default=None, pattern=SHA256_DIGEST)


# A tagged union of one, so another dataset kind is added as a variant
DatasetRef = Annotated[StoredDatasetRef, Field(discriminator="type")]


class CheckpointRef(StrictModel):
    uri: str


class PublishedCheckpointRef(CheckpointRef):
    manifest_digest: str = Field(pattern=SHA256_DIGEST)


class HubModelSource(StrictModel):
    repo_id: str
    revision: str


class ModelStageState(enum.StrEnum):
    MISSING = "MISSING"
    STAGING = "STAGING"
    READY = "READY"
    ERROR = "ERROR"


class StockModelStatus(StrictModel):
    recipe_id: str
    checkpoint_uri: str
    repo_id: str
    revision: str
    state: ModelStageState
    message: str | None = None


class ProducedCheckpoint(StrictModel):
    step: int = Field(ge=0)
    path: str


class PolicyContractSnapshot(StrictModel):
    content: dict[str, object]
    digest: str


PolicyDtype = Literal["float32", "bfloat16"]


class LeRobotCommonHyperParams(StrictModel):
    steps: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    save_freq: int = Field(ge=1)
    num_workers: int = Field(default=4, ge=0, le=64)
    # Shared with lerobot's top-level --seed (model init, dataset shuffling, eval envs), not policy-scoped
    seed: int | None = Field(default=1000)
    # chunk_size controls how many future steps the model predicts and is supervised on.
    # It must match the deployment contract's action_buffer.chunk_size in the inference stage.
    chunk_size: int = Field(default=16, ge=1, le=1000)
    # n_action_steps controls how many of those steps LeRobot's own internal queue hands out before it re-predicts
    n_action_steps: int = Field(default=16, ge=1, le=1000)
    # How often lerobot prints the metrics line. Also the stride the container counts in to recover
    # exact step numbers from that line, which renders steps >= 1000 rounded (`step:1K`).
    log_freq: int = Field(default=200, ge=1)
    # Eval loss over the split's eval episodes every N steps; 0 disables it
    eval_steps: int = Field(default=0, ge=0)
    # Caps each eval pass, split evenly across tasks; 0 evaluates every eval sample
    max_eval_samples: int = Field(default=0, ge=0)
    # Floor of the policy preset's cosine schedule, whose peak is learning_rate; None when the preset has no floor
    scheduler_decay_lr: ClassVar[float | None]

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        # Most lerobot cosine presets have a floor, so a policy must state its own rather than inherit "none"
        if "scheduler_decay_lr" not in cls.__dict__:
            raise TypeError(f"{cls.__name__} must declare scheduler_decay_lr, None if its scheduler has no floor")

    @model_validator(mode="after")
    def _learning_rate_peaks_above_decay_floor(self, info: ValidationInfo) -> Self:
        if self.scheduler_decay_lr is None or (info.context and info.context.get("stored_record")):
            return self
        if self.learning_rate <= self.scheduler_decay_lr:
            raise ValueError(
                f"learning_rate {self.learning_rate} must exceed the schedule's decay floor {self.scheduler_decay_lr}"
            )
        return self

    @model_validator(mode="after")
    def _action_steps_fit_in_chunk(self) -> Self:
        if self.n_action_steps > self.chunk_size:
            raise ValueError(f"n_action_steps {self.n_action_steps} exceeds chunk_size {self.chunk_size}")
        return self

    @model_validator(mode="after")
    def _log_freq_aligns_with_progress_tracking(self, info: ValidationInfo) -> Self:
        if info.context and info.context.get("stored_record"):
            return self
        # TrainerProgress assumes both, else step recovery drifts / no metrics line ever appears
        if self.log_freq > self.steps:
            raise ValueError(f"log_freq {self.log_freq} exceeds steps {self.steps}")
        if self.save_freq % self.log_freq != 0:
            raise ValueError(f"save_freq {self.save_freq} is not a multiple of log_freq {self.log_freq}")
        # otherwise the run ends before a single checkpoint is ever produced
        if self.save_freq > self.steps:
            raise ValueError(f"save_freq {self.save_freq} exceeds steps {self.steps}")
        # The exact-step eval line re-anchors the log_freq count, which drifts unless it lands on a metrics step
        if self.eval_steps % self.log_freq != 0:
            raise ValueError(f"eval_steps {self.eval_steps} is not a multiple of log_freq {self.log_freq}")
        if self.eval_steps > self.steps:
            raise ValueError(f"eval_steps {self.eval_steps} exceeds steps {self.steps}")
        return self


class Gr00tHyperParams(LeRobotCommonHyperParams):
    policy: Literal["gr00t"] = "gr00t"
    # lerobot 0.7.0 GR00T uses diffusers' cosine, which decays to zero
    scheduler_decay_lr: ClassVar[float | None] = None
    # Unfreezes the top N VLM decoder layers
    tune_top_llm_layers: int = Field(default=4, ge=0, le=64)
    # float32 is the native recipe. bfloat16 parameters roughly halve weight, gradient and AdamW state memory so the
    # default recipe fits a 32 GB GPU, at some precision cost
    dtype: PolicyDtype = "float32"


class Pi05HyperParams(LeRobotCommonHyperParams):
    policy: Literal["pi05"] = "pi05"
    # lerobot 0.7.0 PI05Config.scheduler_decay_lr
    scheduler_decay_lr: ClassVar[float | None] = 2.5e-6
    # bfloat16 uses mixed precision training for efficiency
    dtype: PolicyDtype = "float32"
    # Reduces memory usage significantly during training but increases computation time
    gradient_checkpointing: bool = False
    # Freezes only the vision encoder, LLM backbone and action expert still train
    freeze_vision_encoder: bool = False
    # Freezes the entire VLM, training only the action expert and projections
    train_expert_only: bool = False


class MolmoAct2HyperParams(LeRobotCommonHyperParams):
    policy: Literal["molmoact2"] = "molmoact2"
    # lerobot 0.7.0 MolmoAct2Config.scheduler_decay_lr; its scheduler refuses a peak at or below it
    scheduler_decay_lr: ClassVar[float | None] = 1e-6
    # MolmoAct2's own horizon, so its contract's action_buffer.chunk_size is 30
    chunk_size: int = Field(default=30, ge=1, le=1000)
    n_action_steps: int = Field(default=30, ge=1, le=1000)
    dtype: PolicyDtype = "bfloat16"
    gradient_checkpointing: bool = True
    # How the VLM fine-tunes: lora adapters (upstream's default), fft, or freeze; the action expert always trains fully
    train_mode_vlm: Literal["fft", "lora", "freeze"] = "lora"
    # Prompt text describing the robot and its action space
    setup_type: str = Field(default="bimanual franka fr3 robotic arms", min_length=1)
    control_mode: str = Field(default="absolute joint pose", min_length=1)


HyperParams = Annotated[Gr00tHyperParams | Pi05HyperParams | MolmoAct2HyperParams, Field(discriminator="policy")]


class TrackingRequest(StrictModel):
    """What a job tracks; where it goes is the deployment's choice."""

    project: Annotated[str, AfterValidator(trackio_project)]
    # Prefix of the Trackio run name, which defaults to the recipe id
    run_name: str | None = None


class JobTracking(StrictModel):
    project: str
    # Unique per job, so two jobs never merge into one Trackio run
    run_name: str


class SplitRequest(StrictModel):
    # Fraction of each task's episodes held out for later evaluation; lerobot never sees them
    test_fraction: float = Field(default=0.0, ge=0, lt=1)
    # Fraction of each task's non-test episodes lerobot evaluates loss on, with its own ceil-per-task rule
    eval_fraction: float = Field(default=0.0, ge=0, lt=1)
    seed: int = 0

    @model_validator(mode="after")
    def _leaves_training_data(self) -> SplitRequest:
        if self.eval_fraction == 0 and self.test_fraction == 0:
            raise ValueError("Split needs a non-zero eval or test fractions. Set split=None to disable splitting")
        if self.eval_fraction + self.test_fraction >= 1:
            total = self.eval_fraction + self.test_fraction
            raise ValueError(f"eval_fraction + test_fraction must be below 1, got {total}")
        return self


class DatasetSplit(SplitRequest):
    train: tuple[int, ...]
    eval: tuple[int, ...]
    test: tuple[int, ...]


MAX_GPU_COUNT = 8


class ComputeResources(StrictModel):
    gpu_count: int = Field(default=1, ge=1, le=MAX_GPU_COUNT)
    vcpu: int = Field(default=8, ge=1)
    memory_mib: int = Field(default=32768, ge=1)


class ResourceRequest(StrictModel):
    """A client's resources; vCPU and memory left out take the backend's default for the GPU count."""

    gpu_count: int = Field(default=1, ge=1, le=MAX_GPU_COUNT)
    vcpu: int | None = Field(default=None, ge=1)
    memory_mib: int | None = Field(default=None, ge=1)


SPEC_VERSION = 4
# Versions 1 to 3 were internal, so the release code does not read them
MIN_SPEC_VERSION = 4


class JobSpec(StrictModel):
    spec_version: int = Field(default=SPEC_VERSION, ge=MIN_SPEC_VERSION)
    job_id: str = Field(pattern=r"^job-[a-z0-9](?:[a-z0-9-]{0,57}[a-z0-9])?$")
    recipe_id: str
    backend: str
    dataset: DatasetRef
    # From the dataset's meta/stats.json, frozen at submission time like `contract`
    dataset_quantile_stats: bool = False
    base_checkpoint: CheckpointRef | None = None
    output: CheckpointRef
    hyperparams: HyperParams
    contract: PolicyContractSnapshot
    policy_interface_digest: str | None = Field(default=None, pattern=SHA256_DIGEST)
    image_digest: str
    # The image must install exactly this
    trainer_version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*==[^\s=]+$")
    resources: ComputeResources = Field(default_factory=ComputeResources)
    # None runs uncapped
    runtime_timeout_seconds: int | None = Field(default=86400, ge=1)
    smoke: bool = False
    allow_contract_mismatch: bool = False
    tracking: JobTracking | None = None
    split: DatasetSplit | None = None
    # Exact episode indices handed to the trainer, eval last per task; None reads every episode
    episodes: tuple[int, ...] | None = None

    @model_validator(mode="after")
    def _a_stored_dataset_is_pinned(self) -> JobSpec:
        # The trainer verifies content only against a pinned manifest, so an unpinned spec would train unverified
        if self.dataset.manifest_digest is None:
            raise ValueError("a stored dataset needs dataset.manifest_digest")
        # The checkpoint manifest links to it, so without it publication would fail after the whole run
        if self.policy_interface_digest is None:
            raise ValueError("a stored dataset needs policy_interface_digest")
        return self

    @model_validator(mode="after")
    def _eval_loss_has_eval_episodes(self) -> JobSpec:
        eval_steps = self.hyperparams.eval_steps
        if eval_steps and (self.split is None or not self.split.eval):
            raise ValueError(f"eval_steps {eval_steps} needs a split with eval episodes")
        return self


class CompatibleJobSpec(JobSpec):
    model_config = ConfigDict(extra="allow", frozen=True)


class JobState(enum.StrEnum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    PUBLISHING = "PUBLISHING"
    CANCELLING = "CANCELLING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    PUBLISH_FAILED = "PUBLISH_FAILED"
    UNKNOWN = "UNKNOWN"


# A remote trainer uploads its run state, progress included, this often; watching it faster sees nothing new
RUN_SYNC_INTERVAL_SECONDS = 30.0
# Written to the run directory by a trainer that fails before lerobot starts, read back as the job's reason
RUN_FAILURE_REASON = "failure_reason.txt"
# Each committed checkpoint's file inventory with sha256s, written by the trainer
CHECKPOINT_FILES = ".checkpoint_files.json"
CHECKPOINT_COMPLETE = ".checkpoint_complete"


class Progress(StrictModel):
    current: int
    total: int | None = None
    message: str | None = None
    loss: float | None = None
    eval_loss: float | None = None  # latest eval pass, which lags the current step


class ProgressEvent(BaseModel):
    """One `progress.jsonl` line; the trainer's stdout is untrusted, so unknown keys are dropped."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    event: Literal["step", "checkpoint", "eval"]
    step: int = Field(ge=0)
    total: int | None = None
    loss: float | None = None
    lr: float | None = None
    grad_norm: float | None = None
    epoch: float | None = None


class BackendJobState(StrictModel):
    state: JobState
    reason: str | None = None
    progress: Progress | None = None
    # Queued but never schedulable as configured, unlike a wait for capacity
    unplaceable: bool = False


class LogPage(StrictModel):
    lines: tuple[str, ...]
    # Opaque to clients: the cursor it was given once drained, None while the backend has no log yet
    next_cursor: str | None = None


class CompactSubmitJob(StrictModel):
    """Backend-neutral request as a client submits it, before its backend fills in the defaults."""

    recipe_id: str
    dataset: str  # `<uri>` or `<uri>@sha256:<hex>`, which the planner refuses if the manifest moved
    base_checkpoint: str | None = None
    output: str  # a bare name is qualified with the backend's output root
    image_digest: str | None = None  # defaults to the backend's configured trainer image
    owner: str
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    runtime_timeout_seconds: int | None = Field(default=None, ge=1)
    smoke: bool = False
    allow_contract_mismatch: bool = False
    tracking: TrackingRequest | None = None
    split: SplitRequest | None = None


class JobRecord(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    spec: CompatibleJobSpec
    state: JobState
    owner: str
    rendered_argv: tuple[str, ...]
    service_sha: str
    created_at: datetime
    started_at: datetime | None = None
    updated_at: datetime | None = None
    reason: str | None = None
    handle: str | None = None
    progress: Progress | None = None
    output: PublishedCheckpointRef | None = None
    # As submitted, before the smoke caps, so a client can copy the job; None for a full SubmitJob
    request: CompactSubmitJob | None = None

    @field_validator("spec", mode="before")
    @classmethod
    def accept_submission_spec(cls, value: object) -> object:
        if isinstance(value, JobSpec):
            return value.model_dump(mode="python")
        return value

    @field_validator("request", mode="wrap")
    @classmethod
    def drop_unreadable_stored_request(
        cls, value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> CompactSubmitJob | None:
        # A request shape that changed since the job ran only costs its copy, never the record or its reconciliation
        try:
            return cast(CompactSubmitJob | None, handler(value))
        except ValidationError:
            if info.context and info.context.get("stored_record"):
                return None
            raise
