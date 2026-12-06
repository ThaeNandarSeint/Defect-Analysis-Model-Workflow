import re
import uuid
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models import ImageSource, ImageStatus, JobStatus, PipelineStage, VideoStatus
from app.schemas.configs import MODEL_TYPES, DatasetConfig, ExtractionConfig, TrainingConfig

T = TypeVar("T")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


# ---- classes -------------------------------------------------------------
class ClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    prompt_aliases: list[str] = Field(default_factory=list, max_length=20)
    color: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("name must not be blank")
        return v

    @field_validator("color")
    @classmethod
    def _color(cls, v: str | None) -> str | None:
        if v is not None and not _HEX.match(v):
            raise ValueError("color must be #RRGGBB")
        return v

    @field_validator("prompt_aliases")
    @classmethod
    def _aliases(cls, v: list[str]) -> list[str]:
        return [a.strip() for a in v if a.strip()]


class ClassUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=80)
    description: str | None = None
    prompt_aliases: list[str] | None = None
    color: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        return " ".join(v.split()) if v else v

    @field_validator("color")
    @classmethod
    def _color(cls, v: str | None) -> str | None:
        if v is not None and not _HEX.match(v):
            raise ValueError("color must be #RRGGBB")
        return v


class ClassOut(ORM):
    id: uuid.UUID
    name: str
    index: int
    description: str
    prompt_aliases: list[str]
    color: str


# ---- projects ------------------------------------------------------------
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    model_type: str = "rfdetr_small"
    classes: list[ClassCreate] = Field(default_factory=list, max_length=200)
    dataset_config: DatasetConfig = Field(default_factory=DatasetConfig)
    training_config: TrainingConfig = Field(default_factory=TrainingConfig)
    extraction_config: ExtractionConfig = Field(default_factory=ExtractionConfig)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("name must not be blank")
        return v

    @field_validator("model_type")
    @classmethod
    def _model(cls, v: str) -> str:
        if v not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        return v

    @field_validator("classes")
    @classmethod
    def _unique(cls, v: list[ClassCreate]) -> list[ClassCreate]:
        names = [c.name.lower() for c in v]
        if len(names) != len(set(names)):
            raise ValueError("class names must be unique (case-insensitive)")
        return v


class ProjectUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = None
    model_type: str | None = None
    dataset_config: DatasetConfig | None = None
    training_config: TrainingConfig | None = None
    extraction_config: ExtractionConfig | None = None
    archived: bool | None = None

    @field_validator("model_type")
    @classmethod
    def _model(cls, v: str | None) -> str | None:
        if v is not None and v not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        return v


class ProjectSummary(ORM):
    id: uuid.UUID
    name: str
    description: str
    task_type: str
    model_type: str
    archived: bool
    created_at: datetime
    updated_at: datetime
    class_count: int = 0
    image_count: int = 0
    video_count: int = 0


class ProjectOut(ProjectSummary):
    classes: list[ClassOut]
    dataset_config: DatasetConfig
    training_config: TrainingConfig
    extraction_config: ExtractionConfig
    default_dataset_id: uuid.UUID | None = None


# ---- media ---------------------------------------------------------------
class ImageOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    dataset_id: uuid.UUID
    video_id: uuid.UUID | None
    source: ImageSource
    status: ImageStatus
    original_filename: str | None
    width: int
    height: int
    file_size: int
    sharpness: float | None
    frame_index: int | None
    frame_time_s: float | None
    split_group: str
    created_at: datetime


class ImageStatusUpdate(BaseModel):
    status: ImageStatus


class VideoOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    original_filename: str
    file_size: int
    duration_s: float | None
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    codec: str | None
    status: VideoStatus
    extraction_config: dict
    frames_extracted: int
    frames_skipped_duplicate: int
    frames_skipped_blurry: int
    error: str | None
    created_at: datetime


class ExtractRequest(BaseModel):
    config: ExtractionConfig | None = None  # None -> project default
    replace_existing: bool = False


# ---- jobs ----------------------------------------------------------------
class JobOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID | None
    type: str
    stage: PipelineStage
    queue: str
    status: JobStatus
    title: str
    payload: dict
    result: dict
    total_items: int
    processed_items: int
    succeeded_items: int
    failed_items: int
    skipped_items: int
    attempts: int
    max_attempts: int
    cancel_requested: bool
    error: str | None
    log: list
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    progress: float = 0.0
    duration_s: float | None = None


# ---- uploads -------------------------------------------------------------
class RejectedFile(BaseModel):
    filename: str
    reason: str


class UploadReport(BaseModel):
    images_added: int = 0
    duplicates: int = 0
    rejected: list[RejectedFile] = Field(default_factory=list)
    videos: list[VideoOut] = Field(default_factory=list)
    jobs: list[JobOut] = Field(default_factory=list)


# ---- stats / pipeline ----------------------------------------------------
class LabelCount(BaseModel):
    label: str
    count: int


class ProjectStats(BaseModel):
    image_count: int
    active_image_count: int
    excluded_image_count: int
    video_count: int
    total_bytes: int
    by_source: list[LabelCount]
    resolutions: list[LabelCount]
    frames_per_video: list[LabelCount]
    duplicates_skipped: int
    blurry_skipped: int
    class_count: int


class StageStatus(BaseModel):
    stage: PipelineStage
    label: str
    status: str  # not_started | queued | running | succeeded | failed | partial | locked
    phase: int
    available: bool
    total_items: int = 0
    processed_items: int = 0
    succeeded_items: int = 0
    failed_items: int = 0
    duration_s: float | None = None
    active_jobs: int = 0
    last_job_id: uuid.UUID | None = None


class PipelineOut(BaseModel):
    project_id: uuid.UUID
    stages: list[StageStatus]
