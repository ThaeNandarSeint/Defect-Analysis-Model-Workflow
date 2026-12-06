"""Phase 3: grouped splits, manifest determinism, exclusions, exports, download."""
import io
import json
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.jobs.worker import Worker
from app.services import imaging, splits

API = "/api/v1"


# ---------------------------------------------------------------- splits ----
def _groups(n_videos=3, frames=20, singles=40):
    g = {f"video:{i}": frames for i in range(n_videos)}
    g.update({f"img:{i}": 1 for i in range(singles)})
    return g


@pytest.mark.parametrize("strategy", ["balanced", "stable"])
def test_split_is_deterministic_and_whole_groups(strategy):
    ratios = {"train": 0.7, "val": 0.2, "test": 0.1}
    g = _groups()
    a = splits.assign(g, ratios, 7, strategy)
    assert a == splits.assign(dict(reversed(list(g.items()))), ratios, 7, strategy)  # input order doesn't matter
    assert set(a) == set(g) and set(a.values()) <= {"train", "val", "test"}
    assert a != splits.assign(g, ratios, 8, strategy)  # the seed matters


def test_balanced_split_hits_ratios_and_feeds_small_splits():
    ratios = {"train": 0.7, "val": 0.2, "test": 0.1}
    g = _groups()
    a = splits.assign(g, ratios, 1, "balanced")
    tot = {s: sum(n for k, n in g.items() if a[k] == s) for s in ratios}
    assert all(abs(tot[s] / 100 - ratios[s]) <= 0.05 for s in ratios), tot
    # Three equal videos only: each split still gets one rather than train taking two.
    assert sorted(splits.assign({"a": 50, "b": 50, "c": 50}, ratios, 0, "balanced").values()) == ["test", "train", "val"]
    assert "test" not in splits.assign(g, {"train": 0.8, "val": 0.2, "test": 0.0}, 1, "balanced").values()


def test_stable_split_never_moves_existing_groups():
    ratios = {"train": 0.7, "val": 0.2, "test": 0.1}
    g = _groups()
    before = splits.assign(g, ratios, 3, "stable")
    after = splits.assign({**g, **{f"new:{i}": 1 for i in range(50)}}, ratios, 3, "stable")
    assert all(after[k] == v for k, v in before.items())


# ----------------------------------------------------------- integration ----
def _img(seed: int) -> bytes:
    return imaging.encode_jpeg(np.random.default_rng(seed).integers(0, 255, (400, 600, 3), dtype=np.uint8))


def _db():
    from app.core.db import SessionLocal
    return SessionLocal()


@pytest.fixture()
def ds(client):
    """14 images (600x400). 0-5 share a video group. 0-9 have one approved box each; 10 is a reviewed negative,
    11 an unreviewed negative, 12 has an open AI box, 13 has only a tiny box."""
    from app.models import Annotation, AnnotationSource, AnnotationStatus, DatasetImage

    p = client.post(f"{API}/projects", json={"name": "Barbell Plates", "classes": [{"name": "bumper plate"}, {"name": "iron plate"}]}).json()
    files = [("files", (f"i{i:02d}.jpg", _img(i), "image/jpeg")) for i in range(14)]
    assert client.post(f"{API}/projects/{p['id']}/uploads", files=files).json()["images_added"] == 14
    cls = [c["id"] for c in p["classes"]]
    with _db() as db:
        imgs = sorted(db.query(DatasetImage).filter_by(project_id=uuid.UUID(p["id"])).all(), key=lambda i: i.original_filename)
        ids = [str(i.id) for i in imgs]
        for i in imgs[:6]:
            i.split_group = "video:test"
        db.add(Annotation(project_id=imgs[12].project_id, image_id=imgs[12].id, class_id=uuid.UUID(cls[0]),
                          source=AnnotationSource.AI, provider="qwen", model="qwen3-vl-plus", x1=10, y1=10, x2=100, y2=100,
                          status=AnnotationStatus.NEEDS_REVIEW))
        db.commit()
    for n in range(10):
        r = client.post(f"{API}/images/{ids[n]}/annotations", json={"class_id": cls[n % 2], "bbox": [50 + n, 40, 250, 300]})
        assert r.status_code == 200, r.text
    client.post(f"{API}/images/{ids[13]}/annotations", json={"class_id": cls[0], "bbox": [10, 10, 13, 13]})
    assert client.put(f"{API}/images/{ids[10]}/review", json={"reviewed": True}).status_code == 200
    with _db() as db:  # 11 counts as AI-annotated with nothing found
        from app.models import ImageAnnotationState
        db.get(DatasetImage, uuid.UUID(ids[11])).annotation_state = ImageAnnotationState.ANNOTATED
        db.commit()
    return {"project": p, "ids": ids, "classes": cls}


def _cfg(**k):
    return {"splits": {"train": 0.6, "val": 0.2, "test": 0.2}, "seed": 42, "export_formats": ["coco", "yolo", "rfdetr"], **k}


def test_preview_report(client, ds):
    pid = ds["project"]["id"]
    r = client.post(f"{API}/projects/{pid}/dataset-versions/preview", json={"config": _cfg()}).json()
    rep = r["report"]
    assert r["buildable"] and r["existing_version"] is None
    assert rep["images"]["pool"] == 14 and rep["images"]["included"] == 11  # 0-9 + reviewed negative 10
    ex = {k: v["count"] for k, v in rep["images"]["excluded"].items()}
    assert ex == {"negative_unreviewed": 1, "open_annotations": 1, "only_small_boxes": 1}
    assert rep["boxes"]["included"] == 10 and rep["boxes"]["filtered_small"] == 1 and rep["boxes"]["open"] == 1
    assert rep["groups"] == {"total": 6, "spanning_splits": 0}
    assert sum(s["negatives"] for s in rep["splits"].values()) == 1
    assert [c["total"] for c in rep["classes"]] == [5, 5]
    assert rep["lineage"] == [{"source": "manual", "boxes": 10}]
    codes = {w["code"] for w in rep["warnings"]}
    assert {"open_annotations", "negative_unreviewed", "small_boxes", "class_few_train"} <= codes
    # Negatives off / require review change the selection.
    r2 = client.post(f"{API}/projects/{pid}/dataset-versions/preview", json={"config": _cfg(require_image_review=True)}).json()
    assert r2["report"]["images"]["included"] == 1  # only the reviewed negative
    assert not r2["buildable"]  # no boxes -> error


def test_build_is_idempotent_and_exports(client, ds):
    pid = ds["project"]["id"]
    r = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg(), "note": "first"})
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    assert v["version"] == 1 and v["status"] == "building" and not r.json()["reused"]
    assert Worker(["cpu"]).run_once()
    v = client.get(f"{API}/dataset-versions/{v['id']}").json()
    assert v["status"] == "ready" and set(v["exports"]) == {"coco", "yolo", "rfdetr"}, v

    # Same data + config -> same hash -> same version, no new job.
    again = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg()}).json()
    assert again["reused"] and again["version"]["id"] == v["id"] and again["job"] is None
    # The preview says so too.
    assert client.post(f"{API}/projects/{pid}/dataset-versions/preview", json={"config": _cfg()}).json()["existing_version"] == 1

    # Changing the data makes a new version; v1 is untouched.
    with _db() as db:
        from app.models import Annotation, AnnotationStatus
        a = db.query(Annotation).filter_by(status=AnnotationStatus.NEEDS_REVIEW).one()
        a.status = AnnotationStatus.APPROVED
        db.commit()
    v2 = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg()}).json()
    assert not v2["reused"] and v2["version"]["version"] == 2 and v2["version"]["manifest_hash"] != v["manifest_hash"]
    assert client.get(f"{API}/dataset-versions/{v['id']}").json()["counts"]["images"] == 11


def test_export_contents(client, ds, tmp_path):
    pid = ds["project"]["id"]
    v = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg()}).json()["version"]
    assert Worker(["cpu"]).run_once()
    v = client.get(f"{API}/dataset-versions/{v['id']}").json()
    root = Path(tmp_path / "data") / v["exports"]["coco"]["path"]
    vroot = root.parent
    man = json.loads((vroot / "manifest.json").read_text())
    n = {s: len(man["splits"][s]) for s in ("train", "val", "test")}

    # Frames of one video stay together.
    where = {i["group"]: s for s in man["splits"] for i in man["splits"][s] if i["group"] == "video:test"}
    assert len(set(where.values())) == 1

    coco = json.loads((root / "annotations" / "instances_train.json").read_text())
    assert [c["id"] for c in coco["categories"]] == [1, 2] and len(coco["images"]) == n["train"]
    a0 = coco["annotations"][0]
    img0 = next(i for i in coco["images"] if i["id"] == a0["image_id"])
    assert (root / "images" / "train" / img0["file_name"]).exists()
    x, y, w, h = a0["bbox"]
    assert y == 40 and x + w == 250 and y + h == 300 and a0["iscrowd"] == 0
    # Hard links, not copies.
    assert (root / "images" / "train" / img0["file_name"]).stat().st_nlink >= 2

    rf = vroot / "rfdetr"
    for d, s in (("train", "train"), ("valid", "val"), ("test", "test")):
        doc = json.loads((rf / d / "_annotations.coco.json").read_text())
        assert len(doc["images"]) == n[s]
        assert doc["categories"][0] == {"id": 0, "name": "objects", "supercategory": "none"}
        assert all(a["category_id"] >= 1 and a["segmentation"] == [] for a in doc["annotations"])
        assert all((rf / d / i["file_name"]).exists() for i in doc["images"])

    yolo = vroot / "yolo"
    data = (yolo / "data.yaml").read_text()
    assert "nc: 2" in data and '0: "bumper plate"' in data and "train: images/train" in data
    labels = {p.stem: p.read_text() for p in (yolo / "labels").rglob("*.txt")}
    assert len(labels) == sum(n.values())
    assert labels[ds["ids"][10]] == ""  # negative image -> empty label file
    c, cx, cy, bw, bh = labels[ds["ids"][0]].split()
    assert c in ("0", "1") and float(cx) == pytest.approx((50 + 250) / 2 / 600, abs=1e-5) and float(bh) == pytest.approx(260 / 400, abs=1e-5)


def test_download_zip_and_delete(client, ds, tmp_path):
    pid = ds["project"]["id"]
    v = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg(export_formats=["yolo"])}).json()["version"]
    assert client.get(f"{API}/dataset-versions/{v['id']}/download", params={"format": "yolo"}).status_code == 404
    assert Worker(["cpu"]).run_once()
    r = client.get(f"{API}/dataset-versions/{v['id']}/download", params={"format": "yolo"})
    assert r.status_code == 200 and "barbell-plates-v1-yolo.zip" in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    assert "barbell-plates-v1-yolo/manifest.json" in names and "barbell-plates-v1-yolo/data.yaml" in names
    assert json.loads(z.read("barbell-plates-v1-yolo/report.json"))["manifest_hash"] == v["manifest_hash"]
    assert z.testzip() is None

    # Asking for another format reuses the version and only exports what's missing.
    r = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg(export_formats=["yolo", "coco"])}).json()
    assert r["reused"] and r["job"]["payload"]["formats"] == ["coco"]
    assert Worker(["cpu"]).run_once()
    assert set(client.get(f"{API}/dataset-versions/{v['id']}").json()["exports"]) == {"yolo", "coco"}

    vdir = Path(tmp_path / "data") / f"projects/{pid}/datasets/{v['id']}"
    assert vdir.exists()
    assert client.delete(f"{API}/dataset-versions/{v['id']}").status_code == 204
    assert not vdir.exists()
    # Raw images survive deleting the export (hard links).
    assert client.get(f"{API}/images/{ds['ids'][0]}/file").status_code == 200


def test_tampered_manifest_fails_the_export(client, ds, tmp_path):
    pid = ds["project"]["id"]
    v = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": _cfg()}).json()["version"]
    mpath = Path(tmp_path / "data") / f"projects/{pid}/datasets/{v['id']}/manifest.json"
    m = json.loads(mpath.read_text())
    m["splits"]["train"][0]["boxes"] = []
    mpath.write_text(json.dumps(m))
    Worker(["cpu"]).run_once()
    v = client.get(f"{API}/dataset-versions/{v['id']}").json()
    assert v["status"] == "failed" and "hash" in v["error"]


def test_unbuildable_project_is_a_clear_error(client):
    p = client.post(f"{API}/projects", json={"name": "Empty", "classes": [{"name": "x"}]}).json()
    r = client.post(f"{API}/projects/{p['id']}/dataset-versions", json={})
    assert r.status_code == 422 and "No images qualify" in r.json()["detail"]
    pipe = client.get(f"{API}/projects/{p['id']}/pipeline").json()["stages"]
    assert all(s["available"] for s in pipe) and pipe[6]["status"] == "not_started"
