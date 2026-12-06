"""Phase 2: annotations, their provenance, and validation evidence."""
import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, JSONType, Timestamps, UUIDPk
from app.models.entities import _enum


class AnnotationStatus(str, enum.Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class AnnotationSource(str, enum.Enum):
    AI = "ai"
    MANUAL = "manual"


class ProviderResponse(UUIDPk, Timestamps, Base):
    """Every raw provider exchange, kept for debugging and audit (requirement: store raw responses)."""
    __tablename__ = "provider_responses"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    image_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("dataset_images.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("annotation_runs.id", ondelete="SET NULL"), index=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)  # detect | judge
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    request: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)  # prompt + params (no image bytes, no key)
    response: Mapped[dict | None] = mapped_column(JSONType)
    parsed: Mapped[dict | None] = mapped_column(JSONType)
    error: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    usage: Mapped[dict | None] = mapped_column(JSONType)


class AnnotationRun(UUIDPk, Timestamps, Base):
    """One auto-annotation pass (the spec's AnnotationJob): fixed provider/model/config/class snapshot."""
    __tablename__ = "annotation_runs"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    judge_provider: Mapped[str | None] = mapped_column(String(32))
    judge_model: Mapped[str | None] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(32), nullable=False)
    config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    class_snapshot: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    stats: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)


class Annotation(UUIDPk, Timestamps, Base):
    __tablename__ = "annotations"
    __table_args__ = (
        Index("ix_annotations_project_status", "project_id", "status"),
        Index("ix_annotations_image_status", "image_id", "status"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_images.id", ondelete="CASCADE"), nullable=False)
    # RESTRICT: a class with annotations can't be deleted (never silently discard annotations).
    class_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("project_classes.id", ondelete="RESTRICT"), index=True, nullable=False)
    run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("annotation_runs.id", ondelete="SET NULL"), index=True)
    provider_response_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("provider_responses.id", ondelete="SET NULL"))
    source: Mapped[AnnotationSource] = mapped_column(_enum(AnnotationSource, "annotation_source"), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(64))
    # Absolute pixel coordinates in the ORIGINAL image, xyxy.
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    mask_rle: Mapped[dict | None] = mapped_column(JSONType)  # COCO RLE; populated by segmentation providers (SAM)
    raw_label: Mapped[str | None] = mapped_column(String(255))
    score: Mapped[float | None] = mapped_column(Float)  # detector confidence when the provider gives one
    judge_confidence: Mapped[float | None] = mapped_column(Float)
    status: Mapped[AnnotationStatus] = mapped_column(_enum(AnnotationStatus, "annotation_status"), default=AnnotationStatus.PENDING, nullable=False)
    status_reason: Mapped[str | None] = mapped_column(Text)
    # Audit of human edits: the AI's original proposal is never lost.
    original: Mapped[dict | None] = mapped_column(JSONType)
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ValidationResult(UUIDPk, Timestamps, Base):
    __tablename__ = "validation_results"

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_images.id", ondelete="CASCADE"), index=True, nullable=False)
    # NULL for image-level findings (e.g. missed objects).
    annotation_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("annotations.id", ondelete="CASCADE"), index=True)
    run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("annotation_runs.id", ondelete="SET NULL"))
    kind: Mapped[str] = mapped_column(String(16), nullable=False)  # geometric | judge | judge_image
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)  # pass | fail | uncertain
    confidence: Mapped[float | None] = mapped_column(Float)
    checks: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    provider_response_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("provider_responses.id", ondelete="SET NULL"))
