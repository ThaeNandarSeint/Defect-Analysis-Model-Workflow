"""Hardware detection and training readiness.

The probe runs in a short-lived subprocess with the same interpreter, so the API process never imports torch (slow,
hundreds of MB) and a broken torch install shows up as a readable check instead of crashing the API.
"""
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from app.core.config import get_settings
from app.services.system import _cpu_name, _mem_bytes

WEIGHTS_FILE = "rf-detr-small.pth"
MIN_FREE_GB = 3.0  # weights (~0.1 GB) + resume checkpoint (weights + optimizer) + best checkpoints, with headroom

_PROBE = r"""
import json, importlib.metadata as md, importlib.util as u
out = {"packages": {}}
for p in ("torch", "torchvision", "rfdetr", "pytorch_lightning", "pycocotools", "supervision"):
    try: out["packages"][p] = md.version(p)
    except md.PackageNotFoundError: out["packages"][p] = None
if u.find_spec("torch"):
    try:
        import torch
        mps = getattr(torch.backends, "mps", None)
        out["torch"] = {"version": torch.__version__, "cuda": torch.cuda.is_available(),
                        "mps_built": bool(mps and mps.is_built()), "mps": bool(mps and mps.is_available()),
                        "cuda_devices": [{"name": torch.cuda.get_device_name(i), "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                                         for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []}
    except Exception as e:
        out["torch_error"] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""

_cache: dict = {}
_lock = threading.Lock()


def model_cache_dir() -> Path:
    s = get_settings()
    d = s.model_cache_dir or (s.storage_root / "models")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _probe() -> dict:
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            return json.loads(r.stdout.strip().splitlines()[-1])
        return {"packages": {}, "torch_error": r.stderr.strip()[-500:]}
    except Exception as e:  # noqa: BLE001
        return {"packages": {}, "torch_error": f"{type(e).__name__}: {e}"}


def resolve_device(requested: str, hw: dict) -> str:
    t = hw.get("torch") or {}
    if requested != "auto":
        return requested
    return "cuda" if t.get("cuda") else "mps" if t.get("mps") else "cpu"


def hardware(refresh: bool = False) -> dict:
    with _lock:
        if refresh or not _cache or time.monotonic() - _cache["at"] > 300:
            _cache.update(at=time.monotonic(), probe=_probe())
        probe = _cache["probe"]
    s = get_settings()
    fake = s.trainer == "fake"
    pk = probe.get("packages", {})
    t = probe.get("torch") or {}
    free = shutil.disk_usage(s.storage_root if s.storage_root.exists() else Path.cwd()).free
    mem = _mem_bytes()
    device = resolve_device("auto", probe)
    weights = model_cache_dir() / WEIGHTS_FILE
    checks = []

    def check(key, ok, msg_ok, msg_bad, level="error"):
        checks.append({"key": key, "ok": bool(ok), "level": "ok" if ok else level, "message": msg_ok if ok else msg_bad})

    if fake:
        check("trainer", False, "", "CVF_TRAINER=fake: runs use a synthetic trainer (no real model is trained).", "warning")
    else:
        check("torch", t.get("version"), f"PyTorch {t.get('version')}",
              probe.get("torch_error") or "PyTorch is not installed. Install with: pip install -e '.[ml]'")
        check("rfdetr", pk.get("rfdetr") and pk.get("pytorch_lightning"),
              f"rfdetr {pk.get('rfdetr')} with training extras",
              "rfdetr[train] is not installed. Install with: pip install -e '.[ml]'")
        check("accelerator", device != "cpu", f"Accelerator: {device.upper()}",
              "No GPU found: training will run on CPU and be very slow.", "warning")
        check("weights", weights.exists(), f"Pretrained weights cached ({weights.stat().st_size / 1e6:.0f} MB)" if weights.exists() else "",
              f"Pretrained weights download on first run into {weights.parent}.", "info")
    check("disk", free >= MIN_FREE_GB * (1 << 30), f"{free / (1 << 30):.1f} GB free",
          f"Only {free / (1 << 30):.1f} GB free; a run needs about {MIN_FREE_GB:.0f} GB for weights and checkpoints.",
          "warning" if fake else "error")
    rec_batch = 4 if device in ("mps", "cuda") else 2
    if device == "cuda" and t.get("cuda_devices"):
        vram = t["cuda_devices"][0]["memory_bytes"] / (1 << 30)
        rec_batch = 16 if vram >= 24 else 8 if vram >= 12 else 4
    return {
        "device": device, "cpu": _cpu_name(), "memory_bytes": mem, "disk_free_bytes": free,
        "torch": t or None, "packages": pk, "trainer": "fake" if fake else "rfdetr",
        "model_cache_dir": str(model_cache_dir()), "weights_cached": weights.exists(),
        "recommended": {"device": device, "batch_size": rec_batch, "grad_accum_steps": max(1, 16 // rec_batch)},
        "checks": checks, "ready": all(c["ok"] or c["level"] in ("warning", "info") for c in checks),
    }
