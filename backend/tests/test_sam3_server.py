"""The self-hosted SAM server, exercised with a fake Sam3Processor (real weights need a CUDA host)."""
import base64
import importlib.util
import io
import pathlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.providers.masks import rle_decode

SERVER = pathlib.Path(__file__).resolve().parents[2] / "tools" / "sam3_server" / "server.py"


def _load():
    spec = importlib.util.spec_from_file_location("sam3_server", SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTensor:  # mimics torch: .detach().float().cpu().numpy()
    def __init__(self, a): self.a = a
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.a


class FakeProcessor:
    def set_image(self, image):
        self.size = image.size
        return {"img": True}

    def set_text_prompt(self, state, prompt):
        w, h = self.size
        if prompt == "nothing":
            return {"masks": FakeTensor(np.zeros((0, 1, h, w), np.float32)), "boxes": None, "scores": FakeTensor(np.zeros(0))}
        m = np.zeros((2, 1, h // 2, w // 2), np.float32)  # low-res logits-like masks, (N,1,H,W)
        m[0, 0, 5:15, 10:30] = 0.9
        m[1, 0, 0:2, 0:2] = 0.9
        return {"masks": FakeTensor(m), "boxes": None, "scores": FakeTensor(np.array([0.92, 0.1]))}


@pytest.mark.parametrize("prompts,expected", [(["plate"], 1), (["nothing"], 0)])
def test_server_contract(prompts, expected):
    mod = _load()
    c = TestClient(mod.create_app(processor=FakeProcessor()))
    buf = io.BytesIO()
    Image.fromarray(np.zeros((100, 120, 3), np.uint8)).save(buf, "PNG")
    r = c.post("/v1/segment", json={"image": base64.b64encode(buf.getvalue()).decode(), "prompts": prompts, "score_threshold": 0.4})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (120, 100)
    inst = body["results"][0]["instances"]
    assert len(inst) == expected
    if expected:
        m = rle_decode(inst[0]["mask_rle"])
        assert m.shape == (100, 120)  # upsampled to the received image size
        assert inst[0]["box_xyxy"] == [20.0, 10.0, 60.0, 30.0]  # derived from the mask


def test_server_token(monkeypatch):
    monkeypatch.setenv("SAM_SERVER_TOKEN", "s3cret")
    mod = _load()
    c = TestClient(mod.create_app(processor=FakeProcessor()))
    assert c.post("/v1/segment", json={"image": "x", "prompts": ["a"]}).status_code == 401
