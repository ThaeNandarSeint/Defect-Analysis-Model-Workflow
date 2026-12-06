import io
import json
import zipfile

import cv2
import numpy as np

from app.jobs.worker import Worker
from app.services import imaging

API = "/api/v1"


def _jpeg(seed: int, size=(240, 320)) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    return imaging.encode_jpeg(img)


def _video(path, seconds=4, fps=10, scenes=2):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    rng = np.random.default_rng(0)
    bases = [rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(scenes)]
    for i in range(seconds * fps):
        w.write(bases[(i * scenes) // (seconds * fps)])  # static scenes -> near-duplicates
    w.release()


def _project(client, **kw):
    body = {"name": "Barbell plates", "classes": [{"name": "bumper plate"}, {"name": "iron plate"}], **kw}
    r = client.post(f"{API}/projects", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_dhash_hamming():
    a = np.full((64, 64, 3), 10, np.uint8)
    a[:, 32:] = 200
    assert imaging.hamming(imaging.dhash(a), imaging.dhash(a)) == 0
    assert imaging.hamming(imaging.dhash(a), imaging.dhash(a[:, ::-1])) > 10


def test_project_crud_and_classes(client):
    p = _project(client)
    assert [c["index"] for c in p["classes"]] == [0, 1]
    assert client.post(f"{API}/projects", json={"name": "Barbell plates"}).status_code == 409
    r = client.post(f"{API}/projects/{p['id']}/classes", json={"name": "Bumper Plate"})
    assert r.status_code == 409
    r = client.post(f"{API}/projects/{p['id']}/classes", json={"name": "change plate", "prompt_aliases": [" small plate ", ""]})
    assert r.json()["index"] == 2 and r.json()["prompt_aliases"] == ["small plate"]
    bad = client.post(f"{API}/projects", json={"name": "x", "dataset_config": {"splits": {"train": 0.9, "val": 0.2, "test": 0.1}}})
    assert bad.status_code == 422
    r = client.patch(f"{API}/projects/{p['id']}", json={"training_config": {"epochs": 5, "image_size": 640}})
    assert r.json()["training_config"]["epochs"] == 5
    assert client.delete(f"{API}/projects/{p['id']}").status_code == 204


def test_image_upload_dedup_and_reject(client):
    p = _project(client)
    img = _jpeg(1)
    files = [("files", ("a.jpg", img, "image/jpeg")), ("files", ("a_copy.jpg", img, "image/jpeg")),
             ("files", ("notes.txt", b"hi", "text/plain")), ("files", ("broken.png", b"notapng", "image/png"))]
    r = client.post(f"{API}/projects/{p['id']}/uploads", files=files).json()
    assert r["images_added"] == 1 and r["duplicates"] == 1
    assert {x["filename"] for x in r["rejected"]} == {"notes.txt", "broken.png"}
    imgs = client.get(f"{API}/projects/{p['id']}/images").json()
    assert imgs["total"] == 1
    assert client.get(f"{API}/images/{imgs['items'][0]['id']}/thumbnail").status_code == 200


def test_zip_ingest_job(client):
    p = _project(client)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("set/one.jpg", _jpeg(1))
        z.writestr("set/two.png", cv2.imencode(".png", np.full((50, 50, 3), 7, np.uint8))[1].tobytes())
        z.writestr("__MACOSX/._one.jpg", b"junk")
        z.writestr("../../evil.jpg", _jpeg(3))  # zip-slip name must be harmless
        z.writestr("readme.md", b"x")
    r = client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("batch.zip", buf.getvalue(), "application/zip"))]).json()
    assert len(r["jobs"]) == 1
    assert Worker().run_once()
    job = client.get(f"{API}/jobs/{r['jobs'][0]['id']}").json()
    assert job["status"] == "succeeded", job
    assert job["result"] == {"added": 3, "duplicates": 0, "rejected": 1}


def test_video_frame_extraction_dedup_resume(client, tmp_path):
    p = _project(client)
    vp = tmp_path / "clip.mp4"
    _video(vp)
    cfg = {"interval_seconds": 0.5, "dedup_hamming_threshold": 6}
    r = client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("clip.mp4", vp.read_bytes(), "video/mp4"))],
                    data={"extraction_config": json.dumps(cfg)}).json()
    assert len(r["videos"]) == 1 and len(r["jobs"]) == 1, r
    vid = r["videos"][0]["id"]
    assert Worker().run_once()
    v = client.get(f"{API}/videos/{vid}").json()
    assert v["status"] == "extracted", v
    assert v["frames_extracted"] == 2  # two static scenes -> 2 kept
    assert v["frames_skipped_duplicate"] >= 5
    frames = client.get(f"{API}/projects/{p['id']}/images", params={"video_id": vid}).json()["items"]
    assert {f["split_group"] for f in frames} == {f"video:{vid}"}

    # Re-run without replace: idempotent, no new frames.
    job = client.post(f"{API}/videos/{vid}/extract", json={"config": {**cfg, "dedup_hamming_threshold": 0}}).json()
    assert Worker().run_once()
    assert client.get(f"{API}/jobs/{job['id']}").json()["status"] == "succeeded"
    # Duplicate upload of same video is rejected.
    r2 = client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("again.mp4", vp.read_bytes(), "video/mp4"))]).json()
    assert r2["rejected"][0]["reason"].startswith("duplicate video")

    stats = client.get(f"{API}/projects/{p['id']}/stats").json()
    assert stats["video_count"] == 1 and stats["image_count"] >= 2
    pipe = client.get(f"{API}/projects/{p['id']}/pipeline").json()
    assert pipe["stages"][0]["status"] == "succeeded" and pipe["stages"][1]["status"] == "not_started" and pipe["stages"][4]["status"] == "not_started" and all(s["available"] for s in pipe["stages"])


def test_cancel_and_retry(client, tmp_path):
    p = _project(client)
    vp = tmp_path / "c.mp4"
    _video(vp, seconds=2)
    r = client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("c.mp4", vp.read_bytes(), "video/mp4"))]).json()
    jid = r["jobs"][0]["id"]
    assert client.post(f"{API}/jobs/{jid}/cancel").json()["status"] == "cancelled"
    assert client.post(f"{API}/jobs/{jid}/cancel").status_code == 409
    assert client.post(f"{API}/jobs/{jid}/retry").json()["status"] == "queued"
    assert Worker().run_once()
    assert client.get(f"{API}/jobs/{jid}").json()["status"] == "succeeded"
