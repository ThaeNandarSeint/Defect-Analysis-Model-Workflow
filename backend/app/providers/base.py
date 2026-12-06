"""Provider interfaces. Every adapter returns these normalized types, whatever its wire format.

Coordinates are ALWAYS absolute pixels in the ORIGINAL image, (x1, y1, x2, y2).
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class ProviderError(Exception):
    """Raised for failures that should mark the image as failed (and be retryable)."""

    def __init__(self, message: str, exchange: "Exchange | None" = None):
        super().__init__(message)
        self.exchange = exchange


@dataclass
class ClassSpec:
    id: str
    name: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)


@dataclass
class Exchange:
    """One raw request/response, persisted to provider_responses."""
    provider: str
    model: str
    request: dict
    response: dict | None = None
    error: str | None = None
    latency_ms: int | None = None
    usage: dict | None = None
    parsed: dict | None = None
    # Large binary payloads (e.g. SAM mask PNGs) are written to storage, not the DB; the stored response
    # references them as "blob:<name>" and persistence rewrites that to the storage key.
    blobs: dict[str, bytes] = field(default_factory=dict)


@dataclass
class Detection:
    class_id: str | None  # None when the label could not be mapped to a project class
    raw_label: str
    bbox: tuple[float, float, float, float]
    score: float | None = None
    mask_rle: dict | None = None
    notes: list[str] = field(default_factory=list)  # adapter-level warnings for this box -> human review
    exchange_index: int = 0  # which exchange in DetectResult.exchanges produced it


@dataclass
class DetectResult:
    detections: list[Detection]
    exchanges: list[Exchange]
    warnings: list[str] = field(default_factory=list)

    @property
    def exchange(self) -> Exchange:
        return self.exchanges[0]


@dataclass
class BoxVerdict:
    index: int  # position in the detections list given to the judge
    object_present: bool | None
    correct_class: bool | None
    suggested_class_id: str | None
    box_quality: str | None  # good | loose | partial | wrong
    confidence: float | None
    reason: str = ""


@dataclass
class JudgeResult:
    verdicts: dict[int, BoxVerdict]
    missed_objects: list[dict]
    exchange: Exchange
    warnings: list[str] = field(default_factory=list)


class DetectionProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def detect(self, image: np.ndarray, classes: list[ClassSpec]) -> DetectResult: ...


class JudgeProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def judge(self, image: np.ndarray, classes: list[ClassSpec], detections: list[Detection]) -> JudgeResult: ...
