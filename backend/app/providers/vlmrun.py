"""VLM Run gateway (OpenAI-compatible): https://gateway.vlm.run/openai

Detection-style models are selected with `method` and return a JSON payload in message.content:
  {"model", "method", "image_width", "image_height", "content": {"object": "img.detect.bboxes", "items": [...]}}
Boxes are normalized xywh (`bbox_xywh`, 0..1).
"""
import json
import time

import httpx
import numpy as np

from app.core.config import get_settings
from app.providers.base import ClassSpec, Detection, DetectionProvider, DetectResult, ProviderError
from app.providers.geometry import resize_for_qwen
from app.providers.openai_compat import OpenAICompatClient, image_part
from app.providers.parsing import build_label_index, extract_json, match_label


class VlmRunClient(OpenAICompatClient):
    provider = "vlmrun"
    key_env = "VLMRUN_API_KEY"
    default_transport: httpx.BaseTransport | None = None

    def __init__(self, api_key: str | None = None, base_url: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: float | None = None, max_retries: int | None = None, sleep=time.sleep):
        s = get_settings()
        super().__init__(api_key=api_key or s.vlmrun_api_key, base_url=base_url or s.vlmrun_gateway_url, transport=transport,
                         timeout=timeout, max_retries=max_retries, sleep=sleep, allow_anonymous=s.vlmrun_allow_anonymous)


def unwrap_payload(text: str) -> tuple[dict, dict]:
    """Returns (inner payload {"object", "items", ...}, envelope). Tolerates the envelope being present or not."""
    data = extract_json(text) if isinstance(text, str) else text
    if isinstance(data, list):
        return {"items": data}, {}
    if not isinstance(data, dict):
        raise ValueError("payload is not a JSON object")
    inner = data.get("content")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except json.JSONDecodeError:
            inner = None
    if isinstance(inner, dict) and ("items" in inner or "object" in inner):
        return inner, data
    return data, {}


def xywh_norm_to_xyxy_px(b, w: int, h: int) -> tuple[float, float, float, float]:
    x, y, bw, bh = (float(v) for v in b)
    return x * w, y * h, (x + bw) * w, (y + bh) * h


class VlmRunDetector(DetectionProvider):
    """Fixed-vocabulary detectors on the gateway (Florence `od`, RF-DETR `detect`).

    These models do not accept a class list, so their labels are mapped onto project classes by name/alias;
    anything unmatched is recorded as a validation finding, not an annotation. For open-vocabulary classes use SAM 3.1.
    """
    name = "vlmrun"

    def __init__(self, model: str, *, method: str = "od", max_image_side: int = 1280, client: VlmRunClient | None = None):
        self.model, self.method, self.max_side = model, method, max_image_side
        self.client = client or VlmRunClient()

    def detect(self, image: np.ndarray, classes: list[ClassSpec]) -> DetectResult:
        h, w = image.shape[:2]
        sent, _, _ = resize_for_qwen(image, self.max_side)
        text, ex = self.client.complete(model=self.model, content=[image_part(sent)],
                                        extra_body={"method": self.method, "response_format": {"type": "json_object"}},
                                        log_request={"kind": "detect", "original": {"w": w, "h": h},
                                                     "image_sent": {"w": int(sent.shape[1]), "h": int(sent.shape[0])}})
        try:
            payload, _ = unwrap_payload(text)
        except ValueError as e:
            ex.error = f"unparseable output: {e}"
            raise ProviderError(ex.error, ex) from e
        index = build_label_index(classes)
        dets, warnings = [], []
        for it in payload.get("items") or []:
            box = it.get("bbox_xywh") if isinstance(it, dict) else None
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                warnings.append(f"ignored item without bbox_xywh: {str(it)[:120]}")
                continue
            if max(float(v) for v in box) > 1.5:
                warnings.append(f"bbox_xywh not normalized: {box}")
            label = str(it.get("label") or "")
            dets.append(Detection(class_id=match_label(label, index), raw_label=label, bbox=xywh_norm_to_xyxy_px(box, w, h),
                                  score=it.get("score")))
        unmatched = sorted({d.raw_label for d in dets if d.class_id is None})
        if unmatched:
            warnings.append(f"labels not matching any class: {unmatched}")
        ex.parsed = {"object": payload.get("object"), "warnings": warnings,
                     "detections": [{"label": d.raw_label, "class_id": d.class_id, "bbox": [round(v, 2) for v in d.bbox]} for d in dets]}
        return DetectResult(detections=dets, exchanges=[ex], warnings=warnings)
