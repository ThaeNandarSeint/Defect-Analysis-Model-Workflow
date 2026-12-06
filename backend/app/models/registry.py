"""Phase 5: test-split evaluations and the model registry."""
import enum
import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, JSONType, Timestamps, UUIDPk
from app.models.entities import _enum


class EvaluationStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Evaluation(UUIDPk, Timestamps, Base):
    """Metrics of one trained model on its dataset version's TEST split - images never used for training or for
    choosing the best checkpoint (that used val)."""
    __tablename__ = "evaluations"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    training_run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_versions.id", ondelete="RESTRICT"), index=True, nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    split: Mapped[str] = mapped_column(String(8), default="test", nullable=False)
    status: Mapped[EvaluationStatus] = mapped_column(_enum(EvaluationStatus, "evaluation_status"), default=EvaluationStatus.QUEUED, nullable=False)
    model_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    weights_sha256: Mapped[str | None] = mapped_column(String(64))
    num_images: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    map50_95: Mapped[float | None] = mapped_column(Float)
    map50: Mapped[float | None] = mapped_column(Float)
    metrics: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # COCO summary, per-class, curves, confusion
    predictions_key: Mapped[str | None] = mapped_column(String(1024))
    error: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelStage(str, enum.Enum):
    CANDIDATE = "candidate"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class ModelVersion(UUIDPk, Timestamps, Base):
    """A registered model: an immutable copy of trained weights plus everything needed to trust and reproduce it."""
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("project_id", "version", name="uq_model_versions_project_version"),)

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    # RESTRICT: keep the lineage (the run and its dataset) as long as the model is registered.
    training_run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_runs.id", ondelete="RESTRICT"), index=True, nullable=False)
    evaluation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("evaluations.id", ondelete="SET NULL"))
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)  # rfdetr | synthetic: which predictor loads it
    stage: Mapped[ModelStage] = mapped_column(_enum(ModelStage, "model_stage"), default=ModelStage.CANDIDATE, index=True, nullable=False)
    weights_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    weights_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    weights_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    class_names: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    test_map50_95: Mapped[float | None] = mapped_column(Float)
    test_map50: Mapped[float | None] = mapped_column(Float)
    recommended_threshold: Mapped[float | None] = mapped_column(Float)
    card: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
