"""Phase 2b: VLM Run gateway + SAM 3.1 (hosted and self-hosted), masks, cross-vendor judge."""
import base64
import json

import cv2
import httpx
import numpy as np
import pytest

from app.jobs.worker import Worker
from app.providers.base import ClassSpec
from app.providers.geometry import validate_boxes
from app.providers.http_util import post_json
from app.providers.masks import decode_label_map, mask_bbox, rle_area, rle_decode, rle_encode
from app.providers.sam3 import RemoteSamBackend, Sam3Detector, VlmRunSamBackend
from app.providers.vlmrun import VlmRunClient, VlmRunDetector, unwrap_payload
from app.schemas.configs import AnnotationConfig
from app.services import imaging

API = "/api/v1"


def _completion(payload) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}]})


def _png_data_uri(arr: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", arr)[1].tobytes()).decode()


# ---------------------------------------------------------------- masks ----
def test_rle_coco_convention_and_roundtrip():
    m = np.array([[0, 1, 1], [0, 1, 0]], bool)  # column-major: 0,0 | 1,1 | 1,0 -> 0 0 1 1 1 0
    r = rle_encode(m)
    assert r == {"size": [2, 3], "counts": [2, 3, 1]}
    assert rle_area(r) == 3 and (rle_decode(r) == m).all()
    starts_on = np.array([[1, 0], [1, 0]], bool)
    assert rle_encode(starts_on)["counts"][0] == 0  # COCO RLE always starts with a zero-run
    rng = np.random.default_rng(0)
    big = rng.random((97, 131)) > 0.7
    assert (rle_decode(rle_encode(big)) == big).all()
    assert mask_bbox(np.zeros((4, 4), bool)) is None


def test_label_map_resize_is_nearest():
    lm = np.zeros((10, 20), np.uint8)
    lm[2:6, 4:10] = 3
    out = decode_label_map(cv2.imencode(".png", lm)[1].tobytes(), 40, 20)
    assert set(np.unique(out)) == {0, 3}  # no interpolated ids
    assert mask_bbox(out == 3) == (8, 4, 20, 12)


def test_unwrap_payload_variants():
    inner = {"object": "img.detect.bboxes", "items": []}
    assert unwrap_payload(json.dumps(inner))[0] == inner
    assert unwrap_payload(json.dumps({"model": "m", "method": "od", "content": inner}))[0] == inner
    assert unwrap_payload(json.dumps({"model": "m", "content": json.dumps(inner)}))[0] == inner


def test_cross_class_overlap_goes_to_review():
    g = validate_boxes([(0, 0, 100, 100), (2, 1, 101, 99)], ["a", "b"], [0.9, 0.6], 200, 200, min_size=4,
                       max_area_frac=0.95, clip_tol=0.02, dup_iou=0.85, cross_class_iou=0.85, notes=[[], ["adapter note"]])
    assert g[0].ok and not g[0].warnings
    assert g[1].ok and any("another class" in w for w in g[1].warnings) and "adapter note" in g[1].warnings


def test_retry_after_is_honored():
    calls, slept = [], []

    def handler(r):
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "7"}, json={"error": {"type": "rate_limit_exceeded"}}) if len(calls) == 1 \
            else httpx.Response(200, json={"ok": True})

    res = post_json(httpx.Client(transport=httpx.MockTransport(handler)), "http://x/y", {}, {}, max_retries=2, sleep=slept.append)
    assert res.ok and slept and slept[0] >= 7


def test_config_rules():
    with pytest.raises(ValueError):
        AnnotationConfig(provider="sam3", model="facebook/sam3.1", judge_provider="vlmrun", judge_model="facebook/sam3.1")
    AnnotationConfig(provider="sam3", model="facebook/sam3.1", judge_provider="qwen", judge_model="qwen-vl-max")


# ------------------------------------------------------- vlmrun detector ----
def test_vlmrun_od_detector_maps_labels():
    def handler(r):
        body = json.loads(r.content)
        assert body["method"] == "od" and body["model"] == "microsoft/florence-2-base-ft"
        return _completion({"model": "microsoft/florence-2-base-ft", "method": "od", "image_width": 640, "image_height": 480,
                            "content": {"object": "img.detect.bboxes", "items": [
                                {"bbox_xywh": [0.1, 0.2, 0.3, 0.4], "label": "plates"}, {"bbox_xywh": [0.5, 0.5, 0.1, 0.1], "label": "person"}]}})
    det = VlmRunDetector("microsoft/florence-2-base-ft", client=VlmRunClient(api_key="k", transport=httpx.MockTransport(handler)))
    res = det.detect(np.zeros((400, 1000, 3), np.uint8), [ClassSpec("p", "plate")])
    assert res.detections[0].class_id == "p" and res.detections[0].bbox == pytest.approx((100, 80, 400, 240))
    assert res.detections[1].class_id is None and any("person" in w for w in res.warnings)


# ---------------------------------------------------------- sam3 hosted ----
def _sam_gateway(seen: list):
    """Fake VLM Run gateway for facebook/sam3.1 segment: one label map per prompt, at the SENT image size."""
    def handler(r):
        body = json.loads(r.content)
        assert body["method"] == "segment" and body["model"] == "facebook/sam3.1"
        prompt = body["messages"][0]["content"][1]["text"]
        seen.append(prompt)
        b64 = body["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1]
        sent = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        h, w = sent.shape[:2]
        lm = np.zeros((h, w), np.uint8)
        items = []
        if prompt in ("bumper plate", "rubber plate"):  # alias finds the same object again -> must be merged
            lm[h // 4: h // 2, w // 10: w // 3] = 1
            items.append({"bbox_xywh": [0.1, 0.25, 0.233, 0.25], "label": prompt, "score": 0.9 if prompt == "bumper plate" else 0.8, "instance_id": 1})
            lm[0:5, 0:5] = 2
            items.append({"bbox_xywh": [0, 0, 0.01, 0.01], "label": prompt, "score": 0.1, "instance_id": 2})  # below threshold
        elif prompt == "iron plate":
            lm[h // 2: h - 10, w // 2: w - 20] = 1
            items.append({"bbox_xywh": [0.5, 0.5, 0.45, 0.45], "label": prompt, "score": 0.77, "instance_id": 1})
        return _completion({"model": "facebook/sam3.1", "method": "segment", "content": {
            "object": "img.segment.masks", "items": items, "mask": {"format": "png", "height": h, "width": w, "data": _png_data_uri(lm)}}})
    return handler


def test_sam3_vlmrun_backend_masks_boxes_alias_merge():
    seen = []
    client = VlmRunClient(api_key="k", transport=httpx.MockTransport(_sam_gateway(seen)))
    det = Sam3Detector(VlmRunSamBackend("facebook/sam3.1", client), score_threshold=0.4)
    img = np.zeros((600, 900, 3), np.uint8)
    res = det.detect(img, [ClassSpec("b", "bumper plate", aliases=["rubber plate"]), ClassSpec("i", "iron plate")])
    assert seen == ["bumper plate", "rubber plate", "iron plate"]
    assert len(res.exchanges) == 3
    by = {d.class_id: d for d in res.detections}
    assert len(res.detections) == 2  # alias duplicate merged, low score filtered
    b = by["b"]
    assert b.score == 0.9 and b.mask_rle["size"] == [600, 900]
    x1, y1, x2, y2 = b.bbox  # derived from the mask, in ORIGINAL pixels
    assert abs(x1 - 90) < 4 and abs(y1 - 150) < 4 and abs(x2 - 300) < 4 and abs(y2 - 300) < 4
    assert rle_area(b.mask_rle) == pytest.approx((x2 - x1) * (y2 - y1), rel=0.02)
    # Raw response keeps a blob reference instead of a megabyte of base64
    ex0 = res.exchanges[0]
    assert "mask_0.png" in ex0.blobs and "blob:mask_0.png" in ex0.response["choices"][0]["message"]["content"]
    assert ex0.parsed["below_threshold"] == 2 and res.exchanges[0].parsed["merged_alias_duplicates"] == 1


# ---------------------------------------------------------- sam3 remote ----
def test_sam3_remote_backend_contract():
    def handler(r):
        body = json.loads(r.content)
        assert r.url.path == "/v1/segment" and body["prompts"] == ["plate"] and r.headers["authorization"] == "Bearer t"
        sent = cv2.imdecode(np.frombuffer(base64.b64decode(body["image"]), np.uint8), cv2.IMREAD_COLOR)
        h, w = sent.shape[:2]
        m = np.zeros((h, w), bool)
        m[10:50, 20:80] = True
        return httpx.Response(200, json={"model": "sam3.1", "width": w, "height": h, "results": [
            {"prompt": "plate", "instances": [{"score": 0.95, "box_xyxy": [20, 10, 80, 50], "mask_rle": rle_encode(m)}]}]})
    RemoteSamBackend.transport = httpx.MockTransport(handler)
    try:
        det = Sam3Detector(RemoteSamBackend(url="http://gpu-box:8080", token="t"))
        res = det.detect(np.zeros((200, 300, 3), np.uint8), [ClassSpec("p", "plate")])
    finally:
        RemoteSamBackend.transport = None
    d = res.detections[0]
    assert d.bbox == pytest.approx((20, 10, 80, 50), abs=1) and d.mask_rle and not d.notes


# ------------------------------------------------------------ end to end ----
@pytest.fixture()
def gateways(monkeypatch):
    monkeypatch.setenv("VLMRUN_API_KEY", "vk")
    monkeypatch.setenv("CVF_PROVIDER_MAX_RETRIES", "0")
    from app.core import config
    config.get_settings.cache_clear()
    seen = []
    sam = _sam_gateway(seen)

    def handler(r):
        body = json.loads(r.content)
        if body.get("method") == "segment":
            return sam(r)
        # VLM Run chat model acting as judge
        prompt = body["messages"][-1]["content"][1]["text"]
        n = prompt.count("labelled")
        return _completion({"boxes": [{"id": i + 1, "object_present": True, "correct_class": True, "box_quality": "good",
                                       "confidence": 0.93, "reason": "clear"} for i in range(n)], "missed_objects": []})
    VlmRunClient.default_transport = httpx.MockTransport(handler)
    yield seen
    VlmRunClient.default_transport = None
    config.get_settings.cache_clear()


def test_sam3_run_with_cross_vendor_judge(client, gateways):
    p = client.post(f"{API}/projects", json={"name": "Plates", "classes": [
        {"name": "bumper plate", "prompt_aliases": ["rubber plate"]}, {"name": "iron plate"}]}).json()
    img = imaging.encode_jpeg(np.random.default_rng(1).integers(0, 255, (600, 900, 3), dtype=np.uint8))
    client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("a.jpg", img, "image/jpeg"))])
    cfg = {**client.get(f"{API}/projects/{p['id']}/annotation-config").json()["config"],
           "provider": "sam3", "model": "facebook/sam3.1", "sam_backend": "vlmrun", "judge_provider": "vlmrun", "judge_model": "qwen/qwen3.8-27b"}
    assert client.put(f"{API}/projects/{p['id']}/annotation-config", json=cfg).status_code == 200
    r = client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"})
    assert r.status_code == 200, r.text
    assert Worker(["api"]).run_once()
    assert client.get(f"{API}/jobs/{r.json()['job']['id']}").json()["status"] == "succeeded"

    image_id = client.get(f"{API}/projects/{p['id']}/images").json()["items"][0]["id"]
    d = client.get(f"{API}/images/{image_id}/annotations").json()
    anns = d["annotations"]
    assert len(anns) == 2 and all(a["status"] == "approved" and a["provider"] == "sam3" for a in anns)
    bumper = next(a for a in anns if a["raw_label"] == "bumper plate")
    # Each annotation points to the exchange (prompt) that produced it; the mask PNG lives in storage
    pr = client.get(f"{API}/provider-responses/{bumper['provider_response_id']}").json()
    assert pr["request"]["prompt_concept"] == "bumper plate" and pr["request"]["blobs"][0].startswith("storage:projects/")
    assert "storage:projects/" in pr["response"]["choices"][0]["message"]["content"]
    judge = next(v for v in bumper["validations"] if v["kind"] == "judge")
    assert client.get(f"{API}/provider-responses/{judge['provider_response_id']}").json()["provider"] == "vlmrun"

    # Editing the box of a masked annotation keeps the mask in the audit record
    full = client.get(f"{API}/images/{image_id}/annotations").json()
    from app.core.db import SessionLocal
    from app.models import Annotation
    with SessionLocal() as db:
        assert db.get(Annotation, __import__("uuid").UUID(bumper["id"])).mask_rle is not None
    client.patch(f"{API}/annotations/{bumper['id']}", json={"bbox": [50, 100, 320, 320]})
    with SessionLocal() as db:
        a = db.get(Annotation, __import__("uuid").UUID(bumper["id"]))
        assert a.mask_rle is None and a.original["mask_rle"]["size"] == [600, 900]
    assert full["image"]["id"] == image_id


def test_missing_credentials_name_the_right_keys(client, monkeypatch):
    for k in ("VLMRUN_API_KEY", "DASHSCOPE_API_KEY", "SAM_REMOTE_URL"):
        monkeypatch.delenv(k, raising=False)
    from app.core import config
    config.get_settings.cache_clear()
    p = client.post(f"{API}/projects", json={"name": "X", "classes": [{"name": "plate"}]}).json()
    client.post(f"{API}/projects/{p['id']}/uploads", files=[("files", ("a.jpg", imaging.encode_jpeg(np.full((50, 50, 3), 9, np.uint8)), "image/jpeg"))])
    cfg = {**client.get(f"{API}/projects/{p['id']}/annotation-config").json()["config"],
           "provider": "sam3", "model": "sam3.1", "sam_backend": "remote", "judge_provider": "vlmrun", "judge_model": "qwen/qwen3.8-27b"}
    client.put(f"{API}/projects/{p['id']}/annotation-config", json=cfg)
    msg = client.post(f"{API}/projects/{p['id']}/annotation-runs", json={}).json()["detail"]
    assert "SAM_REMOTE_URL" in msg and "VLMRUN_API_KEY" in msg
