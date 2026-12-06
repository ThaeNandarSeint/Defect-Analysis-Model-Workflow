"""Write a dataset version's manifest out as COCO, YOLO or RF-DETR.

Exports read only the frozen manifest, never the live tables, so a version exports identically whenever it is
(re)built. Images are hard-linked from raw storage when the filesystem allows it, so an export costs almost no disk.
"""
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from app.providers.masks import rle_area

SPLIT_DIRS = {
    "coco": {"train": "train", "val": "val", "test": "test"},
    "rfdetr": {"train": "train", "val": "valid", "test": "test"},  # RF-DETR / Roboflow naming
    "yolo": {"train": "train", "val": "val", "test": "test"},
}


def place(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:  # cross-device, or a filesystem without hard links
        shutil.copyfile(src, dst)
    return dst.stat().st_size


def image_name(img: dict) -> str:
    return f"{img['id']}{PurePosixPath(img['file']).suffix.lower() or '.jpg'}"


def _coco_doc(manifest: dict, split: str, info: dict, *, rfdetr: bool, include_masks: bool) -> dict:
    classes = manifest["classes"]
    if rfdetr:
        # Roboflow layout: a synthetic root category 0 that no box uses, real classes 1..N under it. RF-DETR drops the
        # unused root (filter_parent_categories) and also copes if it doesn't remap ids.
        names = {c["name"] for c in classes}
        root = next(n for n in ("objects", "objects_root", "cvf_root") if n not in names)
        cats = [{"id": 0, "name": root, "supercategory": "none"}] + [
            {"id": c["index"] + 1, "name": c["name"], "supercategory": root} for c in classes]
    else:
        cats = [{"id": c["index"] + 1, "name": c["name"], "supercategory": "object"} for c in classes]
    images, anns = [], []
    for n, img in enumerate(manifest["splits"][split], 1):
        images.append({"id": n, "file_name": image_name(img), "width": img["width"], "height": img["height"],
                       "cvf_image_id": img["id"]})
        for b in img["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            w, h = round(x2 - x1, 2), round(y2 - y1, 2)
            seg, area = [], round(w * h, 2)
            if include_masks and not rfdetr and b.get("mask"):
                seg, area = b["mask"], float(rle_area(b["mask"]))
            anns.append({"id": len(anns) + 1, "image_id": n, "category_id": b["c"] + 1, "bbox": [x1, y1, w, h],
                         "area": area, "iscrowd": 0, "segmentation": seg, "cvf_annotation_id": b["id"]})
    return {"info": info, "licenses": [], "categories": cats, "images": images, "annotations": anns}


def export(fmt: str, manifest: dict, src_path: Callable[[str], Path], out: Path, info: dict, include_masks: bool,
           tick: Callable[[], None]) -> dict:
    """Write one format into `out` (must not exist). Returns {files, bytes}."""
    files = size = 0
    dirs = SPLIT_DIRS[fmt]
    out.mkdir(parents=True)
    for split, imgs in manifest["splits"].items():
        d = dirs[split]
        for img in imgs:
            if fmt == "coco":
                dst = out / "images" / d / image_name(img)
            elif fmt == "rfdetr":
                dst = out / d / image_name(img)
            else:
                dst = out / "images" / d / image_name(img)
                lines = []
                for b in img["boxes"]:
                    x1, y1, x2, y2 = b["bbox"]
                    W, H = img["width"], img["height"]
                    lines.append(f"{b['c']} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                lbl = out / "labels" / d / f"{img['id']}.txt"
                lbl.parent.mkdir(parents=True, exist_ok=True)
                lbl.write_text("\n".join(lines) + ("\n" if lines else ""))  # empty file = negative image
                files += 1
            size += place(src_path(img["file"]), dst)
            files += 1
            tick()
        if fmt in ("coco", "rfdetr"):
            doc = _coco_doc(manifest, split, info, rfdetr=fmt == "rfdetr", include_masks=include_masks)
            p = out / ("annotations" if fmt == "coco" else d)
            p = p / (f"instances_{d}.json" if fmt == "coco" else "_annotations.coco.json")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(doc, separators=(",", ":")))
            files += 1
    if fmt == "yolo":
        names = "\n".join(f"  {c['index']}: {json.dumps(c['name'])}" for c in manifest["classes"])
        present = [s for s in ("train", "val", "test") if manifest["splits"][s]]
        paths = "\n".join(f"{'val' if s == 'val' else s}: images/{dirs[s]}" for s in present)
        (out / "data.yaml").write_text(
            f"# {info['description']}\n# manifest {info['manifest_hash']}\npath: .\n{paths}\n"
            f"nc: {len(manifest['classes'])}\nnames:\n{names}\n")
        files += 1
    return {"files": files, "bytes": size}
