"""Self-hosted SAM 3.1 segmentation server (run on a Linux machine with an NVIDIA GPU, CUDA 12.6+).

Implements the contract the CV Model Factory's RemoteSamBackend expects:

  POST /v1/segment   {"image": <base64 JPEG/PNG>, "prompts": ["bumper plate", ...], "score_threshold": 0.4}
  -> {"model": "...", "width": W, "height": H,
      "results": [{"prompt": "...", "instances": [{"score": 0.93, "box_xyxy": [x1,y1,x2,y2], "mask_rle": {"size":[H,W],"counts":[...]}}]}]}

Boxes are derived from the masks (pixel coordinates of the image received). Masks are COCO uncompressed RLE.

Uses Meta's documented image API (github.com/facebookresearch/sam3):
    model = build_sam3_image_model(); processor = Sam3Processor(model)
    state = processor.set_image(pil_image); out = processor.set_text_prompt(state=state, prompt=text)
    out["masks"], out["boxes"], out["scores"]
The tensor shapes/formats of those outputs are not documented in the README, so `_normalize` below accepts the
common layouts and the box is always recomputed from the mask.
"""
import base64
import io
import json
import os
import threading

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, Field


def rle_encode(mask: np.ndarray) -> dict:
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if flat.size == 0:
        return {"size": list(mask.shape[:2]), "counts": []}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(r) for r in runs]}


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def _normalize(out: dict, h: int, w: int) -> list[tuple[float | None, np.ndarray]]:
    """-> [(score, bool mask HxW)] for whatever layout the processor returned."""
    masks, scores = _to_numpy(out.get("masks")), _to_numpy(out.get("scores"))
    if masks is None or masks.size == 0:
        return []
    while masks.ndim > 3 and 1 in masks.shape[:masks.ndim - 2]:  # (N,1,H,W) -> (N,H,W)
        masks = masks.reshape((-1, *masks.shape[-2:]))
    if masks.ndim == 2:
        masks = masks[None]
    if masks.dtype != bool:
        masks = masks > 0.5
    if masks.shape[-2:] != (h, w):
        resized = [np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127 for m in masks]
        masks = np.stack(resized) if resized else masks
    scores = scores.reshape(-1) if scores is not None else [None] * len(masks)
    return [(float(s) if s is not None else None, m) for s, m in zip(scores, masks)]


def segment_image(processor, image: Image.Image, prompts: list[str], score_threshold: float) -> list[dict]:
    w, h = image.size
    state = processor.set_image(image)
    results = []
    for p in prompts:
        out = processor.set_text_prompt(state=state, prompt=p)
        instances = []
        for score, m in _normalize(out, h, w):
            if score is not None and score < score_threshold:
                continue
            ys, xs = np.nonzero(m)
            if xs.size == 0:
                continue
            instances.append({"score": score, "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                              "mask_rle": rle_encode(m)})
        results.append({"prompt": p, "instances": instances})
    return results


class SegmentRequest(BaseModel):
    image: str
    prompts: list[str] = Field(min_length=1, max_length=64)
    score_threshold: float = Field(0.4, ge=0, le=1)


def create_app(processor=None, model_name: str = "sam3.1") -> FastAPI:
    app = FastAPI(title="SAM 3.1 server")
    token = os.environ.get("SAM_SERVER_TOKEN")
    lock = threading.Lock()  # one GPU, one request at a time
    state = {"processor": processor}

    def get_processor():
        if state["processor"] is None:
            from sam3.model.sam3_image_processor import Sam3Processor  # noqa: PLC0415
            from sam3.model_builder import build_sam3_image_model  # noqa: PLC0415
            # Pass checkpoint selection through, e.g. SAM3_BUILD_KWARGS='{"checkpoint_path": "/models/sam3.1.pt"}'.
            # Check the sam3 repo for the exact argument names of your installed version.
            kwargs = json.loads(os.environ.get("SAM3_BUILD_KWARGS", "{}"))
            state["processor"] = Sam3Processor(build_sam3_image_model(**kwargs))
        return state["processor"]

    def auth(authorization: str | None = Header(None)):
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "invalid token")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name, "loaded": state["processor"] is not None}

    @app.post("/v1/segment", dependencies=[Depends(auth)])
    def segment(req: SegmentRequest):
        try:
            img = Image.open(io.BytesIO(base64.b64decode(req.image))).convert("RGB")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"invalid image: {e}") from None
        with lock:
            results = segment_image(get_processor(), img, req.prompts, req.score_threshold)
        return {"model": model_name, "width": img.size[0], "height": img.size[1], "results": results}

    return app


app = create_app(model_name=os.environ.get("SAM_MODEL_NAME", "sam3.1"))
