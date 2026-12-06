"""Typed project configs, stored as JSON on the project and validated on every write."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractionConfig(_Cfg):
    interval_seconds: float = Field(1.0, gt=0, le=3600, description="Sample one frame every N seconds")
    max_frames: int | None = Field(500, ge=1, le=100_000, description="Cap per video (None = no cap)")
    dedup_hamming_threshold: int = Field(6, ge=0, le=64, description="Skip frames whose dHash is within this distance of a recent kept frame (0 = off)")
    dedup_window: int = Field(8, ge=1, le=256, description="How many recent kept frames to compare against")
    min_sharpness: float = Field(0.0, ge=0, description="Laplacian variance threshold; 0 disables blur filtering")
    jpeg_quality: int = Field(92, ge=50, le=100)
    start_seconds: float = Field(0.0, ge=0)
    end_seconds: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _range(self):
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class SplitRatios(_Cfg):
    train: float = Field(0.7, gt=0, lt=1)
    val: float = Field(0.2, ge=0, lt=1)
    test: float = Field(0.1, ge=0, lt=1)

    @model_validator(mode="after")
    def _sum(self):
        if abs(self.train + self.val + self.test - 1.0) > 1e-6:
            raise ValueError("split ratios must sum to 1.0")
        return self


ExportFormat = Literal["coco", "yolo", "rfdetr"]
EXPORT_FORMATS: tuple[str, ...] = ("coco", "yolo", "rfdetr")


class DatasetConfig(_Cfg):
    splits: SplitRatios = Field(default_factory=SplitRatios)
    seed: int = 42
    split_strategy: Literal["balanced", "stable"] = Field(
        "balanced", description="balanced: hit the ratios as closely as groups allow. stable: each group's split depends "
                                "only on (seed, group), so adding data never moves existing images between splits")
    export_formats: list[ExportFormat] = Field(default_factory=lambda: ["coco", "rfdetr"])
    min_box_size_px: int = Field(4, ge=1, description="Approved boxes narrower or shorter than this are left out (and counted)")
    include_negative_images: bool = True
    negatives_require_review: bool = Field(
        True, description="Only use images with no approved boxes as negatives if a human marked them reviewed")
    require_image_review: bool = Field(False, description="Only include images a human marked reviewed")
    include_masks: bool = Field(True, description="Write SAM masks as COCO RLE segmentation in the COCO export")

    @model_validator(mode="after")
    def _formats(self):
        self.export_formats = sorted(set(self.export_formats), key=EXPORT_FORMATS.index)
        if not self.export_formats:
            raise ValueError("choose at least one export format")
        return self


class TrainingConfig(_Cfg):
    epochs: int = Field(50, ge=1, le=1000)
    batch_size: int = Field(4, ge=1, le=256)
    grad_accum_steps: int = Field(4, ge=1, le=64)
    learning_rate: float = Field(1e-4, gt=0, lt=1)
    image_size: int = Field(512, ge=128, le=2048, description="Multiple of 32 for RF-DETR Small (patch 16 x 2 windows)")
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    early_stopping_patience: int | None = Field(10, ge=1, description="Stop after N epochs without val mAP gain; None = off")
    precision: Literal["auto", "fp32"] = Field("auto", description="auto = mixed precision where supported; fp32 if you see NaN losses")
    use_ema: bool = True
    num_workers: int = Field(2, ge=0, le=16)
    seed: int | None = 42
    keep_resume_checkpoint: bool = Field(
        False, description="Keep the large resume checkpoint (weights + optimizer) after a run finishes, to train it longer later")

    @model_validator(mode="before")
    @classmethod
    def _legacy(cls, v):
        if isinstance(v, dict) and "checkpoint_dir" in v:  # Phase 1 field: checkpoints always live in project storage now
            v = {k: x for k, x in v.items() if k != "checkpoint_dir"}
        return v

    @model_validator(mode="after")
    def _divisible(self):
        if self.image_size % 32:
            raise ValueError("image_size must be a multiple of 32")
        return self


MODEL_TYPES = ("rfdetr_small",)  # extended as trainers are registered (Phase 4)


class AnnotationConfig(_Cfg):
    """Per-project auto-annotation + validation settings."""
    provider: Literal["qwen", "vlmrun", "sam3"] = "qwen"
    model: str = Field("qwen3-vl-plus", min_length=1, max_length=64,
                       description="qwen: DashScope model id; vlmrun: gateway model id; sam3: facebook/sam3.1 (vlmrun backend)")
    vlmrun_method: Literal["od", "detect"] = Field("od", description="Gateway method for fixed-vocabulary detectors")
    sam_backend: Literal["vlmrun", "remote"] = Field("vlmrun", description="Hosted on VLM Run, or your own CUDA server")
    sam_score_threshold: float = Field(0.4, ge=0, le=1)
    sam_use_aliases: bool = Field(True, description="Also prompt SAM with each class's aliases (merged per class)")
    store_masks: bool = True
    coord_mode: Literal["auto", "rel1000", "abs_resized"] = Field(
        "auto", description="Qwen3-VL: rel1000 (0-1000 grid); Qwen2.5-VL: abs_resized. auto = infer from model name")
    max_image_side: int = Field(1280, ge=448, le=4096, description="Images are downscaled before upload")
    temperature: float = Field(0.0, ge=0, le=2)
    concurrency: int = Field(4, ge=1, le=16, description="Parallel provider requests")

    judge_enabled: bool = True
    judge_provider: Literal["qwen", "vlmrun"] = "qwen"
    judge_model: str = Field("qwen-vl-max", min_length=1, max_length=64,
                             description="Use a different model than the annotator so the judge is independent")

    # Geometric validation
    min_box_size_px: int = Field(4, ge=1)
    max_box_area_frac: float = Field(0.95, gt=0, le=1, description="Boxes covering more of the image go to review")
    clip_tolerance_frac: float = Field(0.02, ge=0, le=0.2, description="Out-of-bounds slack that is clipped instead of rejected")
    duplicate_iou: float = Field(0.85, gt=0, le=1)
    cross_class_iou: float = Field(0.85, gt=0, le=1, description="Boxes of different classes overlapping this much go to review")

    # Status decision thresholds
    auto_approve_confidence: float = Field(0.85, ge=0, le=1, description="Judge confidence needed to auto-approve")
    auto_reject_confidence: float = Field(0.85, ge=0, le=1, description="Judge confidence needed to auto-reject a box")
    auto_approve_enabled: bool = True

    @model_validator(mode="after")
    def _independent(self):
        if self.judge_enabled and self.judge_provider == self.provider and self.judge_model == self.model:
            raise ValueError("judge_model must differ from the annotation model so the judge is independent")
        if self.judge_enabled and "sam" in self.judge_model.lower():
            raise ValueError("SAM is a segmentation model and cannot act as a judge; choose a chat VLM")
        return self


PROVIDER_DEFAULT_MODEL = {"qwen": "qwen3-vl-plus", "vlmrun": "microsoft/florence-2-base-ft", "sam3": "facebook/sam3.1"}
