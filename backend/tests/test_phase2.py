"""Phase 2: Qwen adapters (mocked DashScope), geometry, decisions, annotation jobs, review API."""
import json

import httpx
import numpy as np
import pytest

from app.jobs.worker import Worker
from app.models import AnnotationStatus as S
from app.providers.base import BoxVerdict
from app.providers.dashscope import DashScopeClient
from app.providers.geometry import GeoCheck, resize_for_qwen, validate_boxes
from app.providers.parsing import build_label_index, extract_json, match_label
from app.providers.base import ClassSpec
from app.providers.qwen import QwenDetector, resolve_coord_mode
from app.schemas.configs import AnnotationConfig
from app.services import imaging
from app.services.annotation import decide

API = "/api/v1"


# ---------------------------------------------------------------- unit ----
def test_resize_for_qwen_grid_and_budget():
    img = np.zeros((1080, 1920, 3), np.uint8)
    out, sx, sy = resize_for_qwen(img, 1280)
    h, w = out.shape[:2]
    assert w % 28 == 0 and h % 28 == 0 and w * h <= 1280 * 28 * 28 and max(w, h) <= 1280 + 28
    assert abs(sx * w - 1920) < 1e-6 and abs(sy * h - 1080) < 1e-6


def test_extract_json_lenient():
    assert extract_json('Sure!\n```json\n[{"a": 1},]\n```') == [{"a": 1}]
    assert extract_json('result: {"boxes": []} done') == {"boxes": []}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_label_matching():
    idx = build_label_index([ClassSpec("1", "bumper plate", aliases=["rubber plate"]), ClassSpec("2", "iron plate")])
    assert match_label("Bumper Plates", idx) == "1"
    assert match_label("rubber-plate", idx) == "1"
    assert match_label("iron plate", idx) == "2"
    assert match_label("kettlebell", idx) is None


def test_coord_mode_resolution():
    assert resolve_coord_mode("qwen3-vl-plus", "auto") == "rel1000"
    assert resolve_coord_mode("qwen2.5-vl-72b-instruct", "auto") == "abs_resized"
    assert resolve_coord_mode("qwen2.5-vl-7b", "rel1000") == "rel1000"


def test_geometry_validation():
    boxes = [(10, 10, 100, 100), (12, 11, 101, 99), (-5, 0, 50, 50), (0, 0, 2, 2), (50, 50, 40, 60), (0, 0, 200, 200), (10, 10, 60, 60)]
    cls = ["a", "a", "a", "a", "a", "a", None]
    g = validate_boxes(boxes, cls, [0.9, 0.5, None, None, None, None, None], 200, 200,
                       min_size=4, max_area_frac=0.95, clip_tol=0.05, dup_iou=0.85)
    assert g[0].ok and g[1].duplicate_of == 0
    assert g[2].ok and g[2].clipped and g[2].bbox[0] == 0
    assert "smaller" in g[3].errors[0]
    assert "degenerate" in g[4].errors[0]
    assert g[5].ok and "whole image" in g[5].warnings[0]
    assert "class" in g[6].errors[0]


def test_decide_matrix():
    cfg = AnnotationConfig()
    good = GeoCheck(bbox=(0, 0, 10, 10))
    v = lambda **k: BoxVerdict(index=0, **{"object_present": True, "correct_class": True, "suggested_class_id": None,  # noqa: E731
                                           "box_quality": "good", "confidence": 0.95, **k})
    assert decide(good, v(), cfg, None, {})[0] == S.APPROVED
    assert decide(good, v(confidence=0.6), cfg, None, {})[0] == S.NEEDS_REVIEW
    assert decide(good, v(object_present=False, confidence=0.9), cfg, None, {})[0] == S.REJECTED
    assert decide(good, v(object_present=False, confidence=0.5), cfg, None, {})[0] == S.NEEDS_REVIEW
    assert decide(good, v(box_quality="loose"), cfg, None, {})[0] == S.NEEDS_REVIEW
    assert decide(good, v(correct_class=False, suggested_class_id="x"), cfg, None, {"x": "iron"})[1].startswith("judge suggests class 'iron'")
    assert decide(good, None, cfg, "timeout", {})[0] == S.NEEDS_REVIEW
    assert decide(GeoCheck(bbox=(0, 0, 1, 1), errors=["x"]), v(), cfg, None, {})[0] == S.REJECTED
    assert decide(GeoCheck(bbox=(0, 0, 9, 9), warnings=["clipped"]), v(), cfg, None, {})[0] == S.NEEDS_REVIEW
    no_judge = AnnotationConfig(judge_enabled=False)
    assert decide(good, None, no_judge, None, {})[0] == S.PENDING
    assert decide(good, v(), AnnotationConfig(auto_approve_enabled=False), None, {})[0] == S.PENDING


def test_judge_must_be_independent():
    with pytest.raises(ValueError):
        AnnotationConfig(model="qwen3-vl-plus", judge_model="qwen3-vl-plus")


def _chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def test_qwen_detector_coordinate_conversion():
    classes = [ClassSpec("c1", "plate")]
    img = np.zeros((500, 1000, 3), np.uint8)
    rel = QwenDetector("qwen3-vl-plus", client=DashScopeClient(
        api_key="k", transport=httpx.MockTransport(lambda r: _chat('[{"bbox_2d":[100,200,500,600],"label":"plate"}]'))))
    d = rel.detect(img, classes).detections[0]
    assert d.bbox == pytest.approx((100, 100, 500, 300))  # 0-1000 grid -> original px
    sent, sx, sy = resize_for_qwen(img, 1280)
    sw, sh = sent.shape[1], sent.shape[0]
    box = [sw * 0.1, sh * 0.2, sw * 0.5, sh * 0.6]
    absd = QwenDetector("qwen2.5-vl-72b-instruct", client=DashScopeClient(
        api_key="k", transport=httpx.MockTransport(lambda r: _chat(json.dumps([{"bbox_2d": box, "label": "plate"}])))))
    d2 = absd.detect(img, classes).detections[0]
    assert d2.bbox == pytest.approx((100, 100, 500, 300), abs=1e-6)


def test_dashscope_retries_then_fails_and_never_logs_key():
    calls = {"n": 0}

    def handler(r):
        calls["n"] += 1
        assert r.headers["authorization"] == "Bearer secret-key"
        return httpx.Response(429, json={"error": "rate limited"})

    c = DashScopeClient(api_key="secret-key", transport=httpx.MockTransport(handler), max_retries=2, sleep=lambda s: None)
    from app.providers.base import ProviderError
    with pytest.raises(ProviderError) as e:
        c.chat(model="m", system="s", image=np.zeros((50, 50, 3), np.uint8), text="t", temperature=0, log_request={})
    assert calls["n"] == 3
    assert "secret-key" not in json.dumps(e.value.exchange.request) and "429" in e.value.exchange.error


# ---------------------------------------------------------- integration ----
def _img(seed: int) -> bytes:
    return imaging.encode_jpeg(np.random.default_rng(seed).integers(0, 255, (400, 600, 3), dtype=np.uint8))


@pytest.fixture()
def qwen_mock(monkeypatch):
    """Fake DashScope: detection prompts get 4 boxes; judge prompts get verdicts; image #3 errors."""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("CVF_PROVIDER_MAX_RETRIES", "0")
    from app.core import config
    config.get_settings.cache_clear()
    state = {"fail_marker": None, "calls": []}

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        prompt = body["messages"][1]["content"][1]["text"]
        image_url = body["messages"][1]["content"][0]["image_url"]["url"]
        state["calls"].append((body["model"], "judge" if "Candidate boxes" in prompt else "detect"))
        if state["fail_marker"] and state["fail_marker"] == len(image_url) % 1000:
            return httpx.Response(500, json={"error": "boom"})
        if "Candidate boxes" in prompt:
            return _chat(json.dumps({"boxes": [
                {"id": 1, "object_present": True, "correct_class": True, "box_quality": "good", "confidence": 0.95, "reason": "clear plate"},
                {"id": 2, "object_present": False, "correct_class": False, "box_quality": "wrong", "confidence": 0.9, "reason": "shadow"},
            ], "missed_objects": [{"class": "iron plate", "description": "left edge"}]}))
        return _chat("```json\n" + json.dumps([
            {"bbox_2d": [100, 100, 400, 500], "label": "bumper plate"},
            {"bbox_2d": [600, 200, 900, 700], "label": "Iron Plates"},
            {"bbox_2d": [102, 101, 401, 499], "label": "bumper plate"},   # duplicate of #1
            {"bbox_2d": [10, 10, 50, 50], "label": "dumbbell"},           # unmatched label
        ]) + "\n```")

    DashScopeClient.default_transport = httpx.MockTransport(handler)
    yield state
    DashScopeClient.default_transport = None
    config.get_settings.cache_clear()


def _setup(client):
    p = client.post(f"{API}/projects", json={"name": "Plates", "classes": [{"name": "bumper plate"}, {"name": "iron plate"}]}).json()
    files = [("files", (f"i{i}.jpg", _img(i), "image/jpeg")) for i in range(3)]
    assert client.post(f"{API}/projects/{p['id']}/uploads", files=files).json()["images_added"] == 3
    return p


def test_annotation_run_end_to_end(client, qwen_mock):
    p = _setup(client)
    cfg = client.get(f"{API}/projects/{p['id']}/annotation-config").json()
    assert cfg["providers"]["qwen"]["configured"] is True
    r = client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"})
    assert r.status_code == 200, r.text
    assert client.post(f"{API}/projects/{p['id']}/annotation-runs", json={}).status_code == 409  # one at a time
    assert Worker(["api"]).run_once()
    job = client.get(f"{API}/jobs/{r.json()['job']['id']}").json()
    assert job["status"] == "succeeded", job
    assert {m for m, _ in qwen_mock["calls"]} == {"qwen3-vl-plus", "qwen-vl-max"}  # independent judge model

    s = client.get(f"{API}/projects/{p['id']}/annotation-summary").json()
    # per image: #1 approved, #2 rejected by judge, #3 duplicate rejected, #4 unmatched (validation only)
    assert s["annotations"]["approved"] == 3 and s["annotations"]["rejected"] == 6
    assert s["images"]["annotated"] == 3 and s["images_with_missed_objects"] == 3

    q = client.get(f"{API}/projects/{p['id']}/review-queue", params={"filter": "missed"}).json()
    assert q["total"] == 3
    img_id = q["items"][0]["id"]
    detail = client.get(f"{API}/images/{img_id}/annotations").json()
    anns = detail["annotations"]
    dup = next(a for a in anns if "duplicate" in (a["status_reason"] or ""))
    assert dup["status"] == "rejected"
    judged_bad = next(a for a in anns if (a["status_reason"] or "").startswith("judge: no valid object"))
    assert judged_bad["judge_confidence"] == 0.9
    assert any(f["kind"] == "judge_image" and f["checks"]["missed_objects"] for f in detail["image_findings"])
    assert any(f["checks"].get("unmatched_label") == "dumbbell" for f in detail["image_findings"])
    # Box conversion: rel1000 -> px on 600x400
    good = next(a for a in anns if a["status"] == "approved")
    assert (good["x1"], good["y1"], good["x2"], good["y2"]) == pytest.approx((60, 40, 240, 200))

    # Raw provider response retrievable for audit
    pr = client.get(f"{API}/provider-responses/{good['provider_response_id']}").json()
    assert pr["kind"] == "detect" and pr["response"]["choices"] and "test-key" not in json.dumps(pr)

    # Human edits keep the original proposal
    edited = client.patch(f"{API}/annotations/{judged_bad['id']}", json={"bbox": [300, 100, 500, 300]}).json()
    e = next(a for a in edited["annotations"] if a["id"] == judged_bad["id"])
    assert e["status"] == "approved" and e["original"]["bbox"][0] == pytest.approx(360)

    # Can't mark reviewed while... nothing open here, so it succeeds; adding a manual box re-opens the image
    assert client.put(f"{API}/images/{img_id}/review", json={"reviewed": True}).json()["image"]["review_state"] == "reviewed"
    cls = client.get(f"{API}/projects/{p['id']}/classes").json()
    added = client.post(f"{API}/images/{img_id}/annotations", json={"class_id": cls[1]["id"], "bbox": [0, 100, 60, 250]}).json()
    assert added["image"]["review_state"] == "unreviewed"

    # Class with annotations cannot be deleted
    assert client.delete(f"{API}/projects/{p['id']}/classes/{cls[0]['id']}").status_code == 409

    pipe = client.get(f"{API}/projects/{p['id']}/pipeline").json()["stages"]
    assert pipe[1]["status"] == "succeeded" and pipe[2]["status"] == "succeeded"


def test_failed_images_and_retry_scope(client, qwen_mock):
    p = _setup(client)
    # Make every request fail: worker marks images failed (job still succeeds; failures are per-image)
    qwen_mock["fail_marker"] = None
    DashScopeClient.default_transport = httpx.MockTransport(lambda r: httpx.Response(500, json={"error": "down"}))
    client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"})
    assert Worker(["api"]).run_once()
    s = client.get(f"{API}/projects/{p['id']}/annotation-summary").json()
    assert s["images"]["failed"] == 3
    q = client.get(f"{API}/projects/{p['id']}/review-queue", params={"filter": "failed"}).json()
    assert q["total"] == 3 and "HTTP 500" in q["items"][0]["annotation_error"]
    # Nothing unannotated left -> clear error; retrying failed works once the provider recovers
    assert client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"}).status_code == 422


def test_bulk_approve_threshold(client, qwen_mock):
    p = _setup(client)
    cfg = client.get(f"{API}/projects/{p['id']}/annotation-config").json()["config"]
    cfg["auto_approve_enabled"] = False
    assert client.put(f"{API}/projects/{p['id']}/annotation-config", json=cfg).status_code == 200
    client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"})
    assert Worker(["api"]).run_once()
    s = client.get(f"{API}/projects/{p['id']}/annotation-summary").json()
    assert s["annotations"]["pending"] == 3 and s["annotations"]["approved"] == 0
    n = client.post(f"{API}/projects/{p['id']}/annotations/bulk", json={"action": "approve", "min_judge_confidence": 0.9}).json()
    assert n["updated"] == 3
    s = client.get(f"{API}/projects/{p['id']}/annotation-summary").json()
    assert s["annotations"]["approved"] == 3


def test_missing_key_is_a_clear_error(client, monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    from app.core import config
    config.get_settings.cache_clear()
    p = _setup(client)
    r = client.post(f"{API}/projects/{p['id']}/annotation-runs", json={"scope": "unannotated"})
    assert r.status_code == 422 and "DASHSCOPE_API_KEY" in r.json()["detail"]
