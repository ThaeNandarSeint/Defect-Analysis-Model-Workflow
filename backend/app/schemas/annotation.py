import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.models import AnnotationSource, AnnotationStatus, ImageAnnotationState, ReviewState
from app.schemas.api import ImageOut, ORM


class RunCreate(BaseModel):
    scope: Literal["unannotated", "failed", "unannotated_and_failed", "selected"] = "unannotated"
    image_ids: list[uuid.UUID] | None = Field(None, max_length=10_000)
    replace_existing: bool = False


class RunOut(ORM):
    id: uuid.UUID
    job_id: uuid.UUID | None
    provider: str
    model: str
    judge_provider: str | None
    judge_model: str | None
    scope: str
    stats: dict
    created_at: datetime


class ValidationOut(ORM):
    id: uuid.UUID
    annotation_id: uuid.UUID | None
    kind: str
    verdict: str
    confidence: float | None
    checks: dict
    provider_response_id: uuid.UUID | None
    created_at: datetime


class AnnotationOut(ORM):
    id: uuid.UUID
    image_id: uuid.UUID
    class_id: uuid.UUID
    run_id: uuid.UUID | None
    provider_response_id: uuid.UUID | None
    source: AnnotationSource
    provider: str | None
    model: str | None
    x1: float
    y1: float
    x2: float
    y2: float
    raw_label: str | None
    score: float | None
    mask_rle: dict | None
    judge_confidence: float | None
    status: AnnotationStatus
    status_reason: str | None
    original: dict | None
    edited_at: datetime | None
    reviewed_at: datetime | None
    created_at: datetime
    validations: list[ValidationOut] = []


class ReviewImageOut(ImageOut):
    annotation_state: ImageAnnotationState
    annotation_error: str | None
    review_state: ReviewState
    counts: dict[str, int] = {}


class ImageAnnotations(BaseModel):
    image: ReviewImageOut
    annotations: list[AnnotationOut]
    image_findings: list[ValidationOut]


class AnnotationCreate(BaseModel):
    class_id: uuid.UUID
    bbox: list[float] = Field(min_length=4, max_length=4)


class AnnotationPatch(BaseModel):
    class_id: uuid.UUID | None = None
    bbox: list[float] | None = Field(None, min_length=4, max_length=4)
    status: AnnotationStatus | None = None


class BulkAction(BaseModel):
    action: Literal["approve", "reject"]
    annotation_ids: list[uuid.UUID] | None = None
    statuses: list[AnnotationStatus] | None = None
    min_judge_confidence: float | None = Field(None, ge=0, le=1)
    class_id: uuid.UUID | None = None


class ReviewStatePatch(BaseModel):
    reviewed: bool


class ProviderResponseOut(ORM):
    id: uuid.UUID
    image_id: uuid.UUID | None
    run_id: uuid.UUID | None
    kind: str
    provider: str
    model: str
    request: dict
    response: dict | None
    parsed: dict | None
    error: str | None
    latency_ms: int | None
    usage: dict | None
    created_at: datetime
