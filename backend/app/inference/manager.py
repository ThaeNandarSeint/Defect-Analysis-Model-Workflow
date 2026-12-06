"""Keeps one warm inference host (app.inference.host) per loaded model, owned by the API process.

Requests to a host are serialised (one model, one GPU); different callers simply queue. Loading a different model
replaces the warm one (LRU of 1 - a 16 GB machine shouldn't hold several detectors plus a training run). A host that
dies is restarted on the next request, and its error is reported instead of hanging the caller.
"""
import atexit
import base64
import itertools
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import app as app_pkg
from app.training.runner import EVENT_PREFIX

LOAD_TIMEOUT_S = 600.0
REQUEST_TIMEOUT_S = 120.0


class InferenceError(Exception):
    pass


@dataclass
class ModelRef:
    id: str
    kind: str
    weights: Path
    class_names: list[str]
    device: str

    @property
    def key(self) -> str:
        return f"{self.id}:{self.device}"


class Host:
    def __init__(self, ref: ModelRef, spec_dir: Path):
        self.ref = ref
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec = spec_dir / f"host-{ref.id}.json"
        spec.write_text(json.dumps({"kind": ref.kind, "weights": str(ref.weights), "class_names": ref.class_names, "device": ref.device}))
        self.log = spec_dir / f"host-{ref.id}.log"
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "app.inference.host", "serve", str(spec)],
                                     cwd=Path(app_pkg.__file__).resolve().parents[1], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=open(self.log, "w"), text=True, bufsize=1)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.ids = itertools.count(1)
        self.ready: dict | None = None
        self.started = time.time()
        self.requests = 0

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def _next(self, timeout: float):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise InferenceError(f"model host did not answer within {timeout:.0f}s") from None
        if line is None:
            raise InferenceError("model host exited: " + self.log_tail())
        return line

    def log_tail(self) -> str:
        try:
            return self.log.read_text()[-1500:].strip() or "(no output)"
        except OSError:
            return "(no log)"

    def wait_ready(self) -> dict:
        end = time.time() + LOAD_TIMEOUT_S
        while self.ready is None:
            line = self._next(max(1.0, end - time.time()))
            if line.startswith(EVENT_PREFIX):
                ev = json.loads(line[len(EVENT_PREFIX):])
                if ev.get("event") == "ready":
                    self.ready = ev
        return self.ready

    def predict(self, image: bytes, threshold: float) -> dict:
        self.wait_ready()
        rid = next(self.ids)
        self.proc.stdin.write(json.dumps({"id": rid, "image_b64": base64.b64encode(image).decode(), "threshold": threshold}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self._next(REQUEST_TIMEOUT_S)
            if not line.startswith("{"):
                continue  # library chatter on stdout
            resp = json.loads(line)
            if resp.get("id") == rid:
                self.requests += 1
                if "error" in resp:
                    raise InferenceError(resp["error"])
                return resp

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Manager:
    def __init__(self):
        self._lock = threading.Lock()
        self._host: Host | None = None

    def predict(self, ref: ModelRef, image: bytes, threshold: float, spec_dir: Path) -> dict:
        with self._lock:
            if self._host is None or self._host.ref.key != ref.key or not self._host.alive():
                if self._host is not None:
                    self._host.stop()
                self._host = Host(ref, spec_dir)
            t = time.perf_counter()
            try:
                out = self._host.predict(image, threshold)
            except InferenceError:
                self._host.stop()
                self._host = None
                raise
            out["total_ms"] = round((time.perf_counter() - t) * 1000, 2)
            out["load_ms"] = self._host.ready.get("load_ms") if self._host.requests == 1 else None
            return out

    def status(self) -> dict:
        h = self._host
        if h is None or not h.alive():
            return {"loaded": None}
        return {"loaded": {"model_id": h.ref.id, "kind": h.ref.kind, "device": h.ref.device, "pid": h.proc.pid,
                           "ready": h.ready is not None, "requests": h.requests, "up_seconds": round(time.time() - h.started)}}

    def unload(self) -> None:
        with self._lock:
            if self._host is not None:
                self._host.stop()
                self._host = None


manager = Manager()
atexit.register(manager.unload)
