"""Phase 4: training runs end to end with the synthetic trainer (same subprocess protocol and files as RF-DETR)."""
import threading
import time

import numpy as np
import pytest

from app.jobs.worker import Worker
from app.services import imaging
from app.services.training import normalise_metrics

API = "/api/v1"


def test_normalise_metrics_picks_best_of_regular_and_ema():
    m = normalise_metrics({"val/mAP_50_95": 0.41, "val/ema_mAP_50_95": 0.44, "val/mAP_50": 0.7, "train/loss": 1.2, "val/loss": 1.4})
    assert m == {"map50_95": 0.41, "map50_95_ema": 0.44, "map50": 0.7, "train_loss": 1.2, "val_loss": 1.4, "best_map50_95": 0.44}
    assert normalise_metrics({"something": 1}) == {}


@pytest.fixture()
def fake(monkeypatch):
    monkeypatch.setenv("CVF_TRAINER", "fake")
    monkeypatch.setenv("CVF_FAKE_EPOCH_SECONDS", "0.05")
    from app.core import config
    config.get_settings.cache_clear()
    yield monkeypatch
    config.get_settings.cache_clear()


@pytest.fixture()
def version(client, fake):
    p = client.post(f"{API}/projects", json={"name": "Plates", "classes": [{"name": "bumper plate"}, {"name": "iron plate"}]}).json()
    files = [("files", (f"i{i}.jpg", imaging.encode_jpeg(np.random.default_rng(i).integers(0, 255, (300, 400, 3), dtype=np.uint8)),
                        "image/jpeg")) for i in range(6)]
    client.post(f"{API}/projects/{p['id']}/uploads", files=files)
    imgs = client.get(f"{API}/projects/{p['id']}/images").json()["items"]
    for n, im in enumerate(imgs):
        client.post(f"{API}/images/{im['id']}/annotations", json={"class_id": p["classes"][n % 2]["id"], "bbox": [20, 20, 200, 200]})
    v = client.post(f"{API}/projects/{p['id']}/dataset-versions", json={"config": {"export_formats": ["coco"]}}).json()["version"]
    assert Worker(["cpu"]).run_once()
    return {"project": p, "version": v}


def _start(client, version, **cfg):
    pid = version["project"]["id"]
    r = client.post(f"{API}/projects/{pid}/training-runs", json={
        "dataset_version_id": version["version"]["id"], "config": {"epochs": 4, **cfg}})
    assert r.status_code == 200, r.text
    assert r.json()["job"]["queue"] == "gpu"
    return r.json()["run"]


def _get(client, run):
    return client.get(f"{API}/training-runs/{run['id']}").json()


def test_hardware_report(client, fake):
    hw = client.get(f"{API}/system/hardware", params={"refresh": True}).json()
    assert hw["trainer"] == "fake" and hw["ready"] and "packages" in hw and hw["recommended"]["batch_size"] >= 1
    assert any(c["key"] == "trainer" for c in hw["checks"])


def test_training_run_to_completion(client, version):
    run = _start(client, version)
    assert run["status"] == "queued" and run["epochs_total"] == 4
    assert not Worker(["cpu", "api"]).run_once()  # training never runs on the cpu/api lane
    assert Worker(["gpu"]).run_once()
    r = _get(client, run)
    assert r["status"] == "succeeded", r["error"]
    assert r["epochs_done"] == 4 and r["best_epoch"] == 4 and r["best_metric"] > 0
    assert r["class_names"] == ["bumper plate", "iron plate"]
    assert "best" in r["files"] and "resume" not in r["files"]  # resume checkpoint cleaned up after success
    assert r["device"] and r["hardware"]["device"] == r["device"]
    m = client.get(f"{API}/training-runs/{run['id']}/metrics").json()
    assert [x["epoch"] for x in m] == [1, 2, 3, 4] and all("map50_95" in x and "train_loss" in x for x in m)
    assert m[-1]["map50_95"] > m[0]["map50_95"]
    # The dataset (auto-exported as RF-DETR for training) is now locked.
    v = client.get(f"{API}/dataset-versions/{version['version']['id']}").json()
    assert "rfdetr" in v["exports"]
    assert client.delete(f"{API}/dataset-versions/{v['id']}").status_code == 409
    pipe = client.get(f"{API}/projects/{version['project']['id']}/pipeline").json()["stages"]
    assert pipe[4]["status"] == "succeeded" and pipe[5]["status"] == "not_started"
    assert client.get(f"{API}/training-runs/{run['id']}/files/best").status_code == 200
    # Defaults remember what you trained with.
    assert client.get(f"{API}/projects/{version['project']['id']}/training-config").json()["epochs"] == 4


def _run_in_thread():
    t = threading.Thread(target=lambda: Worker(["gpu"]).run_once())
    t.start()
    return t


def _wait(client, run, cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        r = _get(client, run)
        if cond(r):
            return r
        time.sleep(0.05)
    raise AssertionError(f"timed out; last state {r['status']} epochs {r['epochs_done']}")


@pytest.mark.parametrize("mode", ["after_epoch", "now"])
def test_stop_and_resume(client, version, mode):
    version_fake = version
    import os
    os.environ["CVF_FAKE_EPOCH_SECONDS"] = "0.4"
    try:
        run = _start(client, version_fake, epochs=6)
        t = _run_in_thread()
        _wait(client, run, lambda r: r["epochs_done"] >= 1)
        assert client.post(f"{API}/training-runs/{run['id']}/stop", json={"mode": mode}).json()["status"] == "stopping"
        t.join(30)
        r = _get(client, run)
        assert r["status"] == "stopped" and 1 <= r["epochs_done"] < 6 and r["resumable"], r
        assert r["job"]["status"] == "cancelled"
        stopped_at = r["epochs_done"]
    finally:
        os.environ["CVF_FAKE_EPOCH_SECONDS"] = "0.05"
    res = client.post(f"{API}/training-runs/{run['id']}/resume", json={})
    assert res.status_code == 200, res.text
    assert "resume from epoch" in res.json()["job"]["title"]
    assert Worker(["gpu"]).run_once()
    r = _get(client, run)
    assert r["status"] == "succeeded" and r["epochs_done"] == 6 and r["resumes"] == 1
    m = client.get(f"{API}/training-runs/{run['id']}/metrics").json()
    assert [x["epoch"] for x in m] == list(range(1, 7))  # no gaps, no duplicates across the stop
    assert any(f"stop requested ({mode})" in line for line in r["log_tail"])
    assert stopped_at < 6


def test_failure_is_resumable(client, version):
    version["project"]  # noqa: B018
    import os
    os.environ["CVF_FAKE_FAIL_AT_EPOCH"] = "3"
    try:
        run = _start(client, version, epochs=4)
        assert Worker(["gpu"]).run_once()
    finally:
        del os.environ["CVF_FAKE_FAIL_AT_EPOCH"]
    r = _get(client, run)
    assert r["status"] == "failed" and "synthetic failure at epoch 3" in r["error"] and r["epochs_done"] == 2 and r["resumable"]
    assert r["job"]["status"] == "failed"
    client.post(f"{API}/training-runs/{run['id']}/resume", json={})
    assert Worker(["gpu"]).run_once()
    assert _get(client, run)["status"] == "succeeded"


def test_extend_finished_run_and_guards(client, version):
    run = _start(client, version, epochs=2, keep_resume_checkpoint=True)
    assert Worker(["gpu"]).run_once()
    r = _get(client, run)
    assert r["status"] == "succeeded" and "resume" in r["files"] and r["resumable"]
    assert client.post(f"{API}/training-runs/{run['id']}/resume", json={}).status_code == 409
    assert client.post(f"{API}/training-runs/{run['id']}/resume", json={"epochs": 2}).status_code == 422
    assert client.post(f"{API}/training-runs/{run['id']}/resume", json={"epochs": 5}).status_code == 200
    assert client.delete(f"{API}/training-runs/{run['id']}").status_code == 409  # active
    assert Worker(["gpu"]).run_once()
    r = _get(client, run)
    assert r["status"] == "succeeded" and r["epochs_done"] == 5 and r["epochs_total"] == 5
    assert client.delete(f"{API}/training-runs/{run['id']}").status_code == 204


def test_cancel_queued_run_from_jobs_page(client, version):
    run = _start(client, version)
    assert client.post(f"{API}/jobs/{run['job_id']}/cancel").status_code == 200
    assert _get(client, run)["status"] == "stopped"
    assert client.post(f"{API}/jobs/{run['job_id']}/retry").status_code == 200
    assert _get(client, run)["status"] == "queued"
    assert Worker(["gpu"]).run_once()
    assert _get(client, run)["status"] == "succeeded"
