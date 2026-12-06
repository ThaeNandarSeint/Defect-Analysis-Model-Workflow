"""Mask utilities: COCO-style uncompressed RLE (column-major), label-map decoding, mask -> bbox."""
import base64

import cv2
import numpy as np


def rle_encode(mask: np.ndarray) -> dict:
    """Binary HxW mask -> {"size": [h, w], "counts": [...]} (COCO uncompressed RLE, Fortran order, starts with zeros)."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    if flat.size == 0:
        return {"size": list(mask.shape[:2]), "counts": []}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(r) for r in runs]}


def rle_decode(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for run in rle["counts"]:
        if val:
            flat[pos:pos + run] = True
        pos += run
        val = not val
    return flat.reshape((h, w), order="F")


def rle_area(rle: dict) -> int:
    return int(sum(rle["counts"][1::2]))


def mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def decode_data_uri(uri: str) -> bytes:
    if not isinstance(uri, str) or "," not in uri:
        raise ValueError("not a data URI")
    return base64.b64decode(uri.split(",", 1)[1])


def decode_label_map(png: bytes, out_w: int, out_h: int) -> np.ndarray:
    """8-bit label map (0 = background, 1..255 = instance_id), resized (nearest) to the original image size."""
    arr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("mask PNG could not be decoded")
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.shape[:2] != (out_h, out_w):
        arr = cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return arr
