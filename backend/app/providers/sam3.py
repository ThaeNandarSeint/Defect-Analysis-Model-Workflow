"""SAM 3.1 promptable concept segmentation as an annotation provider.

Each class name (and optionally its aliases) is a text prompt. Masks are the source of truth: boxes are derived
from them. Two backends:
  - "vlmrun": hosted on the VLM Run gateway (model facebook/sam3.1, method "segment"); one request per prompt.
    Response: items with bbox_xywh (normalized), score, instance_id + ONE PNG label map (pixel = instance_id).
  - "remote": a self-hosted server on a CUDA machine (tools/sam3_server), one request per image for all prompts.
"""
import base64
import hashlib
import time
from dataclasses import dataclass, field

import cv2
import httpx
import numpy as np

from app.core.config import get_settings
from app.providers.base import ClassSpec, Detection, DetectionProvider, DetectResult, Exchange, ProviderError
from app.providers.geometry import iou, resize_max_side
from app.providers.http_util import post_json
from app.providers.masks import decode_data_uri, decode_label_map, mask_bbox, rle_decode, rle_encode
from app.providers.openai_compat import image_part
from app.providers.vlmrun import VlmRunClient, unwrap_payload, xywh_norm_to_xyxy_px
from app.services.imaging import encode_jpeg


@dataclass
class Instance:
    prompt: str
    score: float | None
    box: tuple[float, float, float, float] | None  # in SENT-image px
    mask: np.ndarray | None  # bool, SENT-image size
    exchange_index: int
    notes: list[str] = field(default_factory=list)


class VlmRunSamBackend:
    def __init__(self, model: str = "facebook/sam3.1", client: VlmRunClient | None = None):
        self.model = model
        self.client = client or VlmRunClient()

    def segment(self, image: np.ndarray, prompts: list[str]) -> tuple[list[Instance], list[Exchange], list[str]]:
        h, w = image.shape[:2]
        instances, exchanges, warnings = [], [], []
        part = image_part(image)
        for p in prompts:
            text, ex = self.client.complete(model=self.model, content=[part, {"type": "text", "text": p}],
                                            extra_body={"method": "segment", "response_format": {"type": "json_object"}},
                                            log_request={"kind": "detect", "prompt_concept": p, "image_sent": {"w": w, "h": h}})
            idx = len(exchanges)
            exchanges.append(ex)
            try:
                payload, _ = unwrap_payload(text)
            except ValueError as e:
                ex.error = f"unparseable output: {e}"
                raise ProviderError(ex.error, ex) from e
            label_map = None
            mask_info = payload.get("mask") or {}
            if isinstance(mask_info, dict) and mask_info.get("data"):
                uri = mask_info["data"]
                try:
                    png = decode_data_uri(uri)
                    label_map = decode_label_map(png, w, h)
                    name = f"mask_{idx}.png"
                    ex.blobs[name] = png
                    self._replace_in_response(ex, uri, f"blob:{name}")
                except ValueError as e:
                    warnings.append(f"prompt {p!r}: mask not decodable ({e}); using boxes only")
            for it in payload.get("items") or []:
                if not isinstance(it, dict):
                    continue
                box = it.get("bbox_xywh")
                box_px = xywh_norm_to_xyxy_px(box, w, h) if isinstance(box, (list, tuple)) and len(box) == 4 else None
                m = None
                if label_map is not None and it.get("instance_id") is not None:
                    m = label_map == int(it["instance_id"])
                instances.append(Instance(prompt=p, score=it.get("score"), box=box_px, mask=m, exchange_index=idx))
        return instances, exchanges, warnings

    @staticmethod
    def _replace_in_response(ex: Exchange, uri: str, ref: str) -> None:
        """Swap the (large) base64 mask for a blob reference inside the stored raw response."""
        try:
            msg = ex.response["choices"][0]["message"]
            if isinstance(msg.get("content"), str):
                msg["content"] = msg["content"].replace(uri, ref)
            elif isinstance(msg.get("content"), dict):
                import json  # noqa: PLC0415
                msg["content"] = json.loads(json.dumps(msg["content"]).replace(uri, ref))
        except (KeyError, IndexError, TypeError):
            pass


class RemoteSamBackend:
    """Contract (see tools/sam3_server/README.md):
    POST {url}/v1/segment  {"image": <base64 jpeg>, "prompts": [..], "score_threshold": f}
    -> {"model": str, "width": int, "height": int,
        "results": [{"prompt": str, "instances": [{"score": f, "box_xyxy": [..px..], "mask_rle": {"size":[h,w],"counts":[..]}}]}]}
    """
    transport: httpx.BaseTransport | None = None  # test seam

    def __init__(self, url: str | None = None, token: str | None = None, score_threshold: float = 0.4, sleep=time.sleep):
        s = get_settings()
        self.url = (url or s.sam_remote_url or "").rstrip("/")
        if not self.url:
            raise ProviderError("SAM_REMOTE_URL is not set (URL of your self-hosted SAM 3.1 server)")
        self.token = token or s.sam_remote_token
        self.score_threshold = score_threshold
        self.max_retries = s.provider_max_retries
        self._sleep = sleep
        self._http = httpx.Client(timeout=s.provider_timeout_seconds, transport=RemoteSamBackend.transport)
        self.model = "sam3.1 (self-hosted)"

    def segment(self, image: np.ndarray, prompts: list[str]) -> tuple[list[Instance], list[Exchange], list[str]]:
        h, w = image.shape[:2]
        body = {"image": base64.b64encode(encode_jpeg(image, 92)).decode(), "prompts": prompts, "score_threshold": self.score_threshold}
        ex = Exchange(provider="sam3", model=self.model, request={"kind": "detect", "endpoint": f"{self.url}/v1/segment",
                                                                  "prompts": prompts, "score_threshold": self.score_threshold,
                                                                  "image_sent": {"w": w, "h": h}})
        t0 = time.monotonic()
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        res = post_json(self._http, f"{self.url}/v1/segment", body, headers, self.max_retries, self._sleep)
        ex.latency_ms, ex.response = int((time.monotonic() - t0) * 1000), res.data
        if not res.ok:
            ex.error = res.error
            raise ProviderError(f"SAM server request failed: {res.error}", ex)
        data = res.data or {}
        ex.model = str(data.get("model") or self.model)
        warnings, out = [], []
        if (data.get("width"), data.get("height")) not in ((w, h), (None, None)):
            warnings.append(f"server reports size {data.get('width')}x{data.get('height')}, sent {w}x{h}")
        for r in data.get("results") or []:
            for inst in r.get("instances") or []:
                m = None
                if isinstance(inst.get("mask_rle"), dict):
                    try:
                        m = rle_decode(inst["mask_rle"])
                        if m.shape != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    except (KeyError, ValueError, TypeError) as e:
                        warnings.append(f"bad mask_rle: {e}")
                box = inst.get("box_xyxy")
                out.append(Instance(prompt=str(r.get("prompt", "")), score=inst.get("score"),
                                    box=tuple(float(v) for v in box) if isinstance(box, (list, tuple)) and len(box) == 4 else None,
                                    mask=m, exchange_index=0))
        return out, [ex], warnings


class Sam3Detector(DetectionProvider):
    name = "sam3"

    def __init__(self, backend, *, max_image_side: int = 1280, score_threshold: float = 0.4, use_aliases: bool = True,
                 merge_iou: float = 0.85, store_masks: bool = True):
        self.backend = backend
        self.model = getattr(backend, "model", "sam3.1")
        self.max_side, self.score_threshold, self.use_aliases = max_image_side, score_threshold, use_aliases
        self.merge_iou, self.store_masks = merge_iou, store_masks

    def detect(self, image: np.ndarray, classes: list[ClassSpec]) -> DetectResult:
        H, W = image.shape[:2]
        sent, sx, sy = resize_max_side(image, self.max_side)
        prompt_class: dict[str, str] = {}
        for c in classes:
            for term in [c.name, *(c.aliases if self.use_aliases else [])]:
                prompt_class.setdefault(term.strip(), c.id)
        insts, exchanges, warnings = self.backend.segment(sent, list(prompt_class))

        cands: list[Detection] = []
        below = 0
        for ins in insts:
            if ins.score is not None and ins.score < self.score_threshold:
                below += 1
                continue
            notes: list[str] = []
            rle, box = None, None
            if ins.mask is not None:
                full = cv2.resize(ins.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) \
                    if ins.mask.shape != (H, W) else ins.mask
                box = mask_bbox(full)
                if box is None:
                    notes.append("empty mask; box taken from the model")
                else:
                    if self.store_masks:
                        rle = rle_encode(full)
                    if ins.box is not None:
                        pb = (ins.box[0] * sx, ins.box[1] * sy, ins.box[2] * sx, ins.box[3] * sy)
                        if iou(pb, box) < 0.7:
                            notes.append(f"mask and model box disagree (IoU {iou(pb, box):.2f})")
            if box is None and ins.box is not None:
                box = (ins.box[0] * sx, ins.box[1] * sy, ins.box[2] * sx, ins.box[3] * sy)
            if box is None:
                warnings.append(f"instance for {ins.prompt!r} has neither mask nor box")
                continue
            cands.append(Detection(class_id=prompt_class.get(ins.prompt), raw_label=ins.prompt, bbox=box, score=ins.score,
                                   mask_rle=rle, notes=notes, exchange_index=ins.exchange_index))

        # A class queried with several aliases finds the same object several times: merge within class (keep best score).
        cands.sort(key=lambda d: -(d.score if d.score is not None else 0.0))
        dets: list[Detection] = []
        merged = 0
        for d in cands:
            if any(k.class_id == d.class_id and iou(k.bbox, d.bbox) >= self.merge_iou for k in dets):
                merged += 1
                continue
            dets.append(d)
        if below:
            warnings.append(f"{below} instance(s) below score threshold {self.score_threshold}")
        for i, ex in enumerate(exchanges):
            mine = [d for d in dets if d.exchange_index == i]
            ex.parsed = {"warnings": warnings, "merged_alias_duplicates": merged, "below_threshold": below,
                         "detections": [{"label": d.raw_label, "class_id": d.class_id, "score": d.score,
                                         "bbox": [round(v, 2) for v in d.bbox], "has_mask": d.mask_rle is not None,
                                         "mask_sha1": hashlib.sha1(str(d.mask_rle["counts"]).encode()).hexdigest()[:12] if d.mask_rle else None,
                                         "notes": d.notes} for d in mine]}
        return DetectResult(detections=dets, exchanges=exchanges, warnings=warnings)
