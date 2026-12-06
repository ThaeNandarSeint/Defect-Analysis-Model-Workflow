"""Phase 4: training runs and their per-epoch metrics."""
import enum
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, JSONType, Timestamps, UUIDPk
from app.models.entities import _enum


class TrainingStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"      # stopped by the user; resumable from its last checkpoint
    SUCCEEDED = "succeeded"
    FAILED = "failed"        # resumable if a checkpoint exists


class TrainingRun(UUIDPk, Timestamps, Base):
    __tablename__ = "training_runs"
    __table_args__ = (UniqueConstraint("project_id", "number", name="uq_training_runs_project_number"),)

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    # RESTRICT: a dataset version a model was trained on can't be deleted (lineage).
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_versions.id", ondelete="RESTRICT"), index=True, nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[TrainingStatus] = mapped_column(_enum(TrainingStatus, "training_status"), default=TrainingStatus.QUEUED, index=True, nullable=False)
    config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    device: Mapped[str | None] = mapped_column(String(16))
    hardware: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    class_names: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    epochs_total: Mapped[int] = mapped_column(Integer, nullable=False)
    epochs_done: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    best_metric: Mapped[float | None] = mapped_column(Float)  # val mAP@50:95 of the best epoch
    best_epoch: Mapped[int | None] = mapped_column(Integer)
    live: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # in-epoch progress, phase, eta
    output_prefix: Mapped[str] = mapped_column(String(1024), nullable=False)
    files: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # role -> {key, bytes}
    stop_mode: Mapped[str | None] = mapped_column(String(16))  # after_epoch | now
    resumes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    train_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    log_tail: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    early_stopped: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class TrainingMetric(UUIDPk, Timestamps, Base):
    __tablename__ = "training_metrics"
    __table_args__ = (UniqueConstraint("run_id", "epoch", name="uq_training_metrics_run_epoch"),)

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    epoch: Mapped[int] = mapped_column(Integer, nullable=False)  # 1-based
    metrics: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # everything the trainer logged
