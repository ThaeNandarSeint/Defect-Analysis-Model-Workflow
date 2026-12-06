"""Phase 1 entities. Later phases add annotations, dataset versions, training, registry."""
import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger, Boolean, DateTime, Enum, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, JSONType, Timestamps, UUIDPk


def _enum(e: type[enum.Enum], name: str) -> Enum:
    # Store enum *values* as varchar + check constraint: portable and easy to extend via migration.
    return Enum(e, name=name, native_enum=False, length=32, values_callable=lambda x: [m.value for m in x])


class ImageSource(str, enum.Enum):
    UPLOAD = "upload"
    ZIP = "zip"
    VIDEO_FRAME = "video_frame"


class ImageStatus(str, enum.Enum):
    ACTIVE = "active"
    EXCLUDED = "excluded"


class VideoStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    EXTRACTING = "extracting"
    EXTRACTED = "extracted"
    FAILED = "failed"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, enum.Enum):
    FRAME_EXTRACTION = "frame_extraction"
    ZIP_INGEST = "zip_ingest"
    ANNOTATION = "annotation"
    DATASET_BUILD = "dataset_build"
    TRAINING = "training"
    EVALUATION = "evaluation"


class ImageAnnotationState(str, enum.Enum):
    UNANNOTATED = "unannotated"
    ANNOTATED = "annotated"
    FAILED = "failed"


class ReviewState(str, enum.Enum):
    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"  # a human confirmed the image's final annotation set (incl. "no objects")


class PipelineStage(str, enum.Enum):
    DATA_COLLECTION = "data_collection"
    AUTO_ANNOTATION = "auto_annotation"
    AI_VALIDATION = "ai_validation"
    DATASET_GENERATION = "dataset_generation"
    MODEL_TRAINING = "model_training"
    EVALUATION = "evaluation"
    DEPLOYMENT = "deployment"


class User(UUIDPk, Timestamps, Base):
    __tablename__ = "users"
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(128))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Project(UUIDPk, Timestamps, Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("owner_id", "name", name="uq_projects_owner_name"),)

    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), default="object_detection", nullable=False)
    model_type: Mapped[str] = mapped_column(String(64), default="rfdetr_small", nullable=False)
    dataset_config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    training_config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    extraction_config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    annotation_config: Mapped[dict] = mapped_column(JSONType, default=dict, server_default="{}", nullable=False)
    archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    classes: Mapped[list["ProjectClass"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="ProjectClass.index"
    )
    datasets: Mapped[list["Dataset"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class ProjectClass(UUIDPk, Timestamps, Base):
    __tablename__ = "project_classes"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_project_classes_project_name"),
        UniqueConstraint("project_id", "index", name="uq_project_classes_project_index"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    # Stable integer id used in exports (YOLO class index / COCO category id - 1).
    index: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    # Extra phrasings fed to VLM / SAM text prompts (e.g. "bumper plate", "iron weight plate").
    prompt_aliases: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    color: Mapped[str] = mapped_column(String(9), default="#4dabf7", nullable=False)

    project: Mapped[Project] = relationship(back_populates="classes")


class Dataset(UUIDPk, Timestamps, Base):
    """A pool of raw images inside a project. Versions (Phase 3) snapshot a dataset."""
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_datasets_project_name"),)

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)

    project: Mapped[Project] = relationship(back_populates="datasets")


class Video(UUIDPk, Timestamps, Base):
    __tablename__ = "videos"
    __table_args__ = (UniqueConstraint("project_id", "sha256", name="uq_videos_project_sha256"),)

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    thumbnail_key: Mapped[str | None] = mapped_column(String(1024))
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    duration_s: Mapped[float | None] = mapped_column(Float)
    fps: Mapped[float | None] = mapped_column(Float)
    frame_count: Mapped[int | None] = mapped_column(Integer)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    codec: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[VideoStatus] = mapped_column(_enum(VideoStatus, "video_status"), default=VideoStatus.UPLOADED, index=True, nullable=False)
    extraction_config: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    frames_extracted: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    frames_skipped_duplicate: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    frames_skipped_blurry: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)


class DatasetImage(UUIDPk, Timestamps, Base):
    __tablename__ = "dataset_images"
    __table_args__ = (
        UniqueConstraint("project_id", "sha256", name="uq_dataset_images_project_sha256"),
        UniqueConstraint("video_id", "frame_index", name="uq_dataset_images_video_frame"),
        Index("ix_dataset_images_project_source", "project_id", "source"),
        Index("ix_dataset_images_project_created", "project_id", "created_at"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False)
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False)
    video_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    source: Mapped[ImageSource] = mapped_column(_enum(ImageSource, "image_source"), nullable=False)
    status: Mapped[ImageStatus] = mapped_column(_enum(ImageStatus, "image_status"), default=ImageStatus.ACTIVE, nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(512))
    storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    thumbnail_key: Mapped[str | None] = mapped_column(String(1024))
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    phash: Mapped[str] = mapped_column(String(16), nullable=False)  # 64-bit dHash, hex
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sharpness: Mapped[float | None] = mapped_column(Float)
    frame_index: Mapped[int | None] = mapped_column(Integer)
    frame_time_s: Mapped[float | None] = mapped_column(Float)
    # Leakage guard for Phase 3 splits: all images sharing a group go to the same split.
    split_group: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    annotation_state: Mapped[ImageAnnotationState] = mapped_column(
        _enum(ImageAnnotationState, "image_annotation_state"), default=ImageAnnotationState.UNANNOTATED,
        server_default=ImageAnnotationState.UNANNOTATED.value, index=True, nullable=False)
    annotation_error: Mapped[str | None] = mapped_column(Text)
    annotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    review_state: Mapped[ReviewState] = mapped_column(
        _enum(ReviewState, "review_state"), default=ReviewState.UNREVIEWED, server_default=ReviewState.UNREVIEWED.value,
        nullable=False)


class Job(UUIDPk, Timestamps, Base):
    """Durable background job; also the source of truth for pipeline stage progress."""
    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_status_queue_created", "status", "queue", "created_at"),
        Index("ix_jobs_project_stage", "project_id", "stage"),
    )

    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(48), nullable=False)
    stage: Mapped[PipelineStage] = mapped_column(_enum(PipelineStage, "pipeline_stage"), nullable=False)
    queue: Mapped[str] = mapped_column(String(16), default="cpu", nullable=False)
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "job_status"), default=JobStatus.QUEUED, nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    payload: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    result: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    total_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    succeeded_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    log: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String(128))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
