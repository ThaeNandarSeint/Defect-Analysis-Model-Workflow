"""Qwen-VL adapters (detector + judge) over DashScope.

Coordinate conventions differ by generation and are normalized here:
  - Qwen3-VL      -> relative 0..1000 grid           ("rel1000")
  - Qwen2.5-VL    -> absolute px of the image it saw  ("abs_resized")
We pre-resize to Qwen's 28-px grid so "the image it saw" == the image we sent.
"""
import json

import numpy as np

from app.providers.base import (
    BoxVerdict, ClassSpec, Detection, DetectionProvider, DetectResult, JudgeProvider, JudgeResult, ProviderError,
)
from app.providers.dashscope import DashScopeClient
from app.providers.geometry import draw_numbered_boxes, resize_for_qwen
from app.providers.parsing import build_label_index, extract_json, match_label


def resolve_coord_mode(model: str, mode: str) -> str:
    if mode != "auto":
        return mode
    m = model.lower().replace("_", ".")
    return "abs_resized" if ("qwen2.5" in m or "qwen2-" in m) else "rel1000"


def _class_lines(classes: list[ClassSpec]) -> str:
    lines = []
    for c in classes:
        extra = []
        if c.description:
            extra.append(c.description)
        if c.aliases:
            extra.append("also called: " + ", ".join(c.aliases))
        lines.append(f'- "{c.name}"' + (f" ({'; '.join(extra)})" if extra else ""))
    return "\n".join(lines)


DETECT_SYSTEM = "You are a precise object detection annotator. You output only JSON."


def detect_prompt(classes: list[ClassSpec], coord_mode: str) -> str:
    coords = ("integers on a 0-1000 grid relative to the image width and height"
              if coord_mode == "rel1000" else "absolute pixel coordinates of this image")
    return (
        "Locate EVERY instance of the following object classes in the image:\n"
        f"{_class_lines(classes)}\n\n"
        "Rules:\n"
        "- One entry per individual object; do not merge adjacent objects into one box.\n"
        "- Boxes must tightly enclose the whole visible object.\n"
        "- Include partially visible or occluded objects.\n"
        "- Use the class name exactly as written above for \"label\".\n"
        "- If no listed object is present, output [].\n\n"
        f'Output a JSON array: [{{"bbox_2d": [x1, y1, x2, y2], "label": "<class name>"}}], where coordinates are {coords}.'
    )


class QwenDetector(DetectionProvider):
    name = "qwen"

    def __init__(self, model: str, *, coord_mode: str = "auto", max_image_side: int = 1280, temperature: float = 0.0,
                 client: DashScopeClient | None = None):
        self.model = model
        self.coord_mode = resolve_coord_mode(model, coord_mode)
        self.max_side = max_image_side
        self.temperature = temperature
        self.client = client or DashScopeClient()

    def detect(self, image: np.ndarray, classes: list[ClassSpec]) -> DetectResult:
        h, w = image.shape[:2]
        sent, sx, sy = resize_for_qwen(image, self.max_side)
        sh, sw = sent.shape[:2]
        prompt = detect_prompt(classes, self.coord_mode)
        text, ex = self.client.chat(model=self.model, system=DETECT_SYSTEM, image=sent, text=prompt, temperature=self.temperature,
                                    log_request={"kind": "detect", "coord_mode": self.coord_mode, "original": {"w": w, "h": h}})
        try:
            data = extract_json(text)
        except ValueError as e:
            ex.error = f"unparseable output: {e}"
            raise ProviderError(ex.error, ex) from e
        if isinstance(data, dict):  # tolerate {"objects": [...]} style wrappers
            data = next((v for v in data.values() if isinstance(v, list)), [data] if "bbox_2d" in data else [])
        index = build_label_index(classes)
        dets, warnings = [], []
        for item in data if isinstance(data, list) else []:
            if not isinstance(item, dict):
                warnings.append(f"ignored non-object item: {str(item)[:80]}")
                continue
            box = item.get("bbox_2d") or item.get("bbox") or item.get("box")
            label = str(item.get("label") or item.get("class") or "")
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                warnings.append(f"ignored item without a 4-number box: {json.dumps(item)[:120]}")
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                warnings.append(f"ignored non-numeric box: {box}")
                continue
            if self.coord_mode == "rel1000":
                if max(x1, y1, x2, y2) > 1000.5:
                    warnings.append(f"coordinate > 1000 in rel1000 mode: {box} (is coord_mode right for this model?)")
                bx = (x1 / 1000 * w, y1 / 1000 * h, x2 / 1000 * w, y2 / 1000 * h)
            else:
                if x2 > sw * 1.02 or y2 > sh * 1.02:
                    warnings.append(f"box exceeds sent image {sw}x{sh}: {box} (model may use a different coord system)")
                bx = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            dets.append(Detection(class_id=match_label(label, index), raw_label=label, bbox=bx))
        unmatched = sorted({d.raw_label for d in dets if d.class_id is None})
        if unmatched:
            warnings.append(f"labels not matching any class: {unmatched}")
        ex.parsed = {"detections": [{"label": d.raw_label, "class_id": d.class_id, "bbox": [round(v, 2) for v in d.bbox]} for d in dets],
                     "warnings": warnings}
        return DetectResult(detections=dets, exchanges=[ex], warnings=warnings)


JUDGE_SYSTEM = "You are a meticulous annotation quality reviewer. You output only JSON."


def judge_prompt(classes: list[ClassSpec], dets: list[Detection], names: dict[str, str]) -> str:
    boxes = "\n".join(f'#{i + 1}: labelled "{names.get(d.class_id or "", d.raw_label)}"' for i, d in enumerate(dets)) or "(no boxes)"
    return (
        "The image shows candidate annotations drawn as coloured rectangles, each with a number in its top-left corner.\n"
        f"Valid classes:\n{_class_lines(classes)}\n\nCandidate boxes:\n{boxes}\n\n"
        "For EACH numbered box decide:\n"
        "- object_present: is there really an object of a valid class inside the box?\n"
        "- correct_class: is the label correct? If not, give suggested_class (a valid class name) or null.\n"
        "- box_quality: \"good\" (tight, whole object), \"loose\" (much extra background), \"partial\" (cuts off part of the object), "
        "or \"wrong\" (does not correspond to an object).\n"
        "- confidence: 0.0-1.0, how sure you are about this assessment.\n"
        "- reason: one short sentence.\n"
        "Also list objects of the valid classes that have NO box (missed_objects).\n\n"
        'Output JSON: {"boxes": [{"id": 1, "object_present": true, "correct_class": true, "suggested_class": null, '
        '"box_quality": "good", "confidence": 0.9, "reason": "..."}], '
        '"missed_objects": [{"class": "<class name>", "description": "where it is"}]}'
    )


def _bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return {"true": True, "yes": True, "false": False, "no": False}.get(v.strip().lower())
    return None


class VlmJudge(JudgeProvider):
    """Judge over any OpenAI-compatible chat VLM (DashScope Qwen, VLM Run chat models, ...)."""

    def __init__(self, model: str, *, client, max_image_side: int = 1280, temperature: float = 0.0):
        self.model = model
        self.max_side = max_image_side
        self.temperature = temperature
        self.client = client
        self.name = client.provider


    def judge(self, image: np.ndarray, classes: list[ClassSpec], detections: list[Detection]) -> JudgeResult:
        overlay = draw_numbered_boxes(image, [d.bbox for d in detections])
        sent, _, _ = resize_for_qwen(overlay, self.max_side)
        names = {c.id: c.name for c in classes}
        prompt = judge_prompt(classes, detections, names)
        text, ex = self.client.chat(model=self.model, system=JUDGE_SYSTEM, image=sent, text=prompt, temperature=self.temperature,
                                    log_request={"kind": "judge", "n_boxes": len(detections)})
        try:
            data = extract_json(text)
        except ValueError as e:
            ex.error = f"unparseable output: {e}"
            raise ProviderError(ex.error, ex) from e
        if isinstance(data, list):
            data = {"boxes": data}
        index = build_label_index(classes)
        verdicts: dict[int, BoxVerdict] = {}
        warnings = []
        for b in data.get("boxes") or []:
            if not isinstance(b, dict):
                continue
            try:
                idx = int(b.get("id")) - 1
            except (TypeError, ValueError):
                warnings.append(f"verdict without a valid id: {str(b)[:80]}")
                continue
            if not 0 <= idx < len(detections):
                warnings.append(f"verdict for unknown box #{idx + 1}")
                continue
            conf = b.get("confidence")
            try:
                conf = min(1.0, max(0.0, float(conf))) if conf is not None else None
            except (TypeError, ValueError):
                conf = None
            q = str(b.get("box_quality") or "").lower() or None
            sug = b.get("suggested_class")
            verdicts[idx] = BoxVerdict(
                index=idx, object_present=_bool(b.get("object_present")), correct_class=_bool(b.get("correct_class")),
                suggested_class_id=match_label(str(sug), index) if sug else None,
                box_quality=q if q in {"good", "loose", "partial", "wrong"} else None, confidence=conf,
                reason=str(b.get("reason") or "")[:500],
            )
        missing = [i + 1 for i in range(len(detections)) if i not in verdicts]
        if missing:
            warnings.append(f"judge gave no verdict for boxes {missing}")
        missed = [m for m in (data.get("missed_objects") or []) if isinstance(m, dict)][:50]
        ex.parsed = {"verdicts": {k + 1: vars(v) for k, v in verdicts.items()}, "missed_objects": missed, "warnings": warnings}
        return JudgeResult(verdicts=verdicts, missed_objects=missed, exchange=ex, warnings=warnings)


class QwenJudge(VlmJudge):
    def __init__(self, model: str, *, max_image_side: int = 1280, temperature: float = 0.0, client: DashScopeClient | None = None):
        super().__init__(model, client=client or DashScopeClient(), max_image_side=max_image_side, temperature=temperature)
