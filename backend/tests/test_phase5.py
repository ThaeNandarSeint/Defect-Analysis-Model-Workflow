"""Phase 5: test-split evaluation, registry, inference (HTTP + WebSocket) with the synthetic model kind."""
import json
import os
import signal
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.jobs.worker import Worker
from app.services import metrics

API = "/api/v1"
BLUE, ORANGE = (200, 80, 30), (30, 120, 230)  # BGR: class 0, class 1


# ------------------------------------------------------------------ metrics ----
def test_metrics_perfect_and_confused():
    gt = {"a": [{"c": 0, "bbox": [10, 10, 50, 50]}, {"c": 1, "bbox": [60, 60, 90, 90]}], "b": [{"c": 0, "bbox": [5, 5, 40, 40]}]}
    sizes = {"a": (100, 100), "b": (100, 100)}
    perfect = {k: [{**g, "score": 0.9} for g in v] for k, v in gt.items()}
    m = metrics.evaluate(gt, perfect, sizes, ["x", "y"])
    assert m["summary"]["map50_95"] == pytest.approx(1.0) and m["summary"]["map50"] == pytest.approx(1.0)
    assert [c["ap50"] for c in m["per_class"]] == pytest.approx([1.0, 1.0])
    assert m["at_threshold"]["f1"] == 1.0 and m["confusion"]["matrix"] == [[2, 0, 0], [0, 1, 0], [0, 0, 0]]
    swapped = {k: [{**g, "c": 1 - g["c"], "score": 0.9} for g in v] for k, v in gt.items()}
    m = metrics.evaluate(gt, swapped, sizes, ["x", "y"])
    assert m["summary"]["map50"] == 0.0 and m["confusion"]["matrix"][0][1] == 2 and m["confusion"]["matrix"][1][0] == 1
    m = metrics.evaluate(gt, {}, sizes, ["x", "y"])
    assert m["summary"]["map50_95"] == 0.0 and m["confusion"]["matrix"][0][2] == 2  # all missed -> background column
    # A low-score false positive is cut by the recommended threshold.
    noisy = {k: v + [{"c": 0, "bbox": [70, 0, 99, 20], "score": 0.1}] for k, v in perfect.items()}
    assert metrics.evaluate(gt, noisy, sizes, ["x", "y"])["recommended_threshold"] > 0.1


def _scene(seed: int):
    rng = np.random.default_rng(seed)
    img = rng.integers(110, 150, (240, 320, 3), dtype=np.uint8)
    img[..., 0] = img[..., 1] = img[..., 2]  # grey noise: no saturation
    boxes = []
    for cell, (cx, cy) in enumerate([(10, 10), (170, 10), (10, 125), (170, 125)]):
        if rng.random() < 0.35 and boxes:
            continue
        c = int(rng.integers(0, 2))
        w, h = int(rng.integers(50, 130)), int(rng.integers(40, 100))
        cv2.rectangle(img, (cx, cy), (cx + w, cy + h), BLUE if c == 0 else ORANGE, -1)
        boxes.append((c, cx, cy, cx + w + 1, cy + h + 1))
    return img, boxes


def test_synthetic_predictor_finds_coloured_objects(tmp_path):
    from app.inference.predictors import SyntheticPredictor
    from app.training.runner import colour_prototypes  # noqa: F401 - same hue logic used in training
    w = tmp_path / "w.pth"
    hsv = lambda bgr: float(cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0, 0])  # noqa: E731
    w.write_text(json.dumps({"kind": "cvf-synthetic", "class_names": ["blue", "orange"], "hue": {"0": hsv(BLUE), "1": hsv(ORANGE)}}))
    img, boxes = _scene(3)
    dets = SyntheticPredictor(w).predict(img, 0.3)
    assert sorted(d["c"] for d in dets) == sorted(b[0] for b in boxes)
    for d in dets:
        assert any(metrics._iou(d["bbox"], b[1:]) > 0.9 for b in boxes if b[0] == d["c"])


# -------------------------------------------------------------------- e2e ------
@pytest.fixture()
def trained(client, monkeypatch):
    monkeypatch.setenv("CVF_TRAINER", "fake")
    monkeypatch.setenv("CVF_FAKE_EPOCH_SECONDS", "0.02")
    from app.core import config
    config.get_settings.cache_clear()
    p = client.post(f"{API}/projects", json={"name": "Colours", "classes": [{"name": "blue plate"}, {"name": "orange plate"}]}).json()
    scenes = {f"s{i:02d}.jpg": _scene(i) for i in range(20)}
    files = [("files", (n, cv2.imencode(".png", im)[1].tobytes(), "image/png")) for n, (im, _) in scenes.items()]
    assert client.post(f"{API}/projects/{p['id']}/uploads", files=files).json()["images_added"] == 20
    for im in client.get(f"{API}/projects/{p['id']}/images", params={"page_size": 100}).json()["items"]:
        for c, *bb in scenes[im["original_filename"]][1]:
            client.post(f"{API}/images/{im['id']}/annotations", json={"class_id": p["classes"][c]["id"], "bbox": bb})
    v = client.post(f"{API}/projects/{p['id']}/dataset-versions", json={"config": {
        "splits": {"train": 0.6, "val": 0.2, "test": 0.2}, "export_formats": ["rfdetr"]}}).json()["version"]
    assert Worker(["cpu"]).run_once()
    run = client.post(f"{API}/projects/{p['id']}/training-runs", json={"dataset_version_id": v["id"], "config": {"epochs": 2}}).json()["run"]
    assert Worker(["gpu"]).run_once()
    yield {"project": p, "version": v, "run": run, "scenes": scenes}
    from app.inference.manager import manager
    manager.unload()
    config.get_settings.cache_clear()


def test_evaluate_register_promote_predict(client, trained, tmp_path):
    pid, run = trained["project"]["id"], trained["run"]
    r = client.post(f"{API}/training-runs/{run['id']}/evaluations", json={})
    assert r.status_code == 200, r.text
    ev = r.json()["evaluation"]
    assert ev["split"] == "test" and ev["model_kind"] == "synthetic" and r.json()["job"]["queue"] == "gpu"
    assert Worker(["gpu"]).run_once()
    ev = client.get(f"{API}/evaluations/{ev['id']}").json()
    assert ev["status"] == "succeeded", ev["error"]
    man = json.loads((tmp_path / "data" / f"projects/{pid}/datasets/{trained['version']['id']}/manifest.json").read_text())
    test_ids = {i["id"] for i in man["splits"]["test"]}
    assert ev["num_images"] == len(test_ids) == ev["metrics"]["images"]
    preds = [json.loads(x)["image"] for x in client.get(f"{API}/evaluations/{ev['id']}/predictions").text.splitlines()]
    assert set(preds) == test_ids  # test split only: never train or val images
    assert ev["map50"] > 0.8 and ev["map50_95"] > 0.5, ev["metrics"]["summary"]
    assert len(ev["metrics"]["per_class"]) == 2 and ev["metrics"]["confusion"]["labels"][-1] == "background"
    assert 0 < ev["metrics"]["recommended_threshold"] < 1 and ev["metrics"]["latency_ms"]["mean"] >= 0
    # Same weights + same frozen split -> the same evaluation, not a re-run.
    again = client.post(f"{API}/training-runs/{run['id']}/evaluations", json={}).json()
    assert again["reused"] and again["evaluation"]["id"] == ev["id"]

    m = client.post(f"{API}/projects/{pid}/models", json={"training_run_id": run["id"]})
    assert m.status_code == 200, m.text
    m = m.json()
    assert m["version"] == 1 and m["stage"] == "candidate" and m["evaluation_id"] == ev["id"]
    assert m["test_map50_95"] == pytest.approx(ev["map50_95"]) and m["card"]["dataset"]["manifest_hash"] == trained["version"]["manifest_hash"]
    assert m["card"]["model"]["synthetic"] is True and m["card"]["evaluation"]["split"] == "test"
    assert client.post(f"{API}/projects/{pid}/models", json={"training_run_id": run["id"]}).status_code == 409  # same weights
    assert client.patch(f"{API}/models/{m['id']}", json={"stage": "production"}).json()["stage"] == "production"
    pipe = client.get(f"{API}/projects/{pid}/pipeline").json()["stages"]
    assert [s["status"] for s in pipe[5:]] == ["succeeded", "succeeded"]
    assert client.delete(f"{API}/models/{m['id']}").status_code == 409
    assert client.delete(f"{API}/training-runs/{run['id']}").status_code == 409  # lineage kept
    assert client.get(f"{API}/models/{m['id']}/weights").status_code == 200
    assert client.get(f"{API}/models/{m['id']}/card").json()["stage"] == "production"

    img, boxes = _scene(99)
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    out = client.post(f"{API}/models/{m['id']}/predict", files={"file": ("x.jpg", jpg, "image/jpeg")}, data={"threshold": "0.3"}).json()
    assert out["width"] == 320 and out["model"]["version"] == 1 and out["inference_ms"] >= 0
    assert sorted(d["class_name"] for d in out["detections"]) == sorted(["blue plate", "orange plate"][b[0]] for b in boxes)
    status = client.get(f"{API}/inference/status").json()["loaded"]
    assert status["model_id"] == m["id"] and status["ready"]

    with client.websocket_connect(f"{API}/models/{m['id']}/stream") as ws:
        ws.send_text(json.dumps({"threshold": 0.3}))
        for _ in range(3):
            ws.send_bytes(jpg)
            frame = ws.receive_json()
            assert len(frame["detections"]) == len(boxes) and "total_ms" in frame

    # A crashed model host is replaced on the next request.
    os.kill(status["pid"], signal.SIGKILL)
    out = client.post(f"{API}/models/{m['id']}/predict", files={"file": ("x.jpg", jpg, "image/jpeg")}, data={"threshold": "0.3"})
    if out.status_code != 200:  # the request that discovers the dead host reports it; the next one restarts it
        out = client.post(f"{API}/models/{m['id']}/predict", files={"file": ("x.jpg", jpg, "image/jpeg")}, data={"threshold": "0.3"})
    assert out.status_code == 200 and client.get(f"{API}/inference/status").json()["loaded"]["pid"] != status["pid"]


def test_guards(client, trained):
    pid, run = trained["project"]["id"], trained["run"]
    m = client.post(f"{API}/projects/{pid}/models", json={"training_run_id": run["id"]}).json()
    assert m["evaluation_id"] is None and m["test_map50_95"] is None
    r = client.patch(f"{API}/models/{m['id']}", json={"stage": "production"})
    assert r.status_code == 422 and "test split" in r.json()["detail"]
    assert client.delete(f"{API}/models/{m['id']}").status_code == 204
    # A dataset version without a test split can't be evaluated.
    v = client.post(f"{API}/projects/{pid}/dataset-versions", json={"config": {
        "splits": {"train": 0.8, "val": 0.2, "test": 0.0}, "export_formats": ["rfdetr"]}}).json()["version"]
    assert Worker(["cpu"]).run_once()
    r2 = client.post(f"{API}/projects/{pid}/training-runs", json={"dataset_version_id": v["id"], "config": {"epochs": 1}}).json()["run"]
    assert Worker(["gpu"]).run_once()
    r = client.post(f"{API}/training-runs/{r2['id']}/evaluations", json={})
    assert r.status_code == 422 and "no test split" in r.json()["detail"]
    assert Path  # noqa: B018
