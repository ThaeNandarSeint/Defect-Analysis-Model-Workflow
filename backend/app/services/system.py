"""Lightweight environment report. Full hardware/model compatibility checks arrive in Phase 4."""
import importlib.util
import os
import platform
import shutil
import subprocess

from app.core.config import get_settings
from app.services.video import ffmpeg_available


def _mem_bytes() -> int | None:
    try:
        if platform.system() == "Darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:  # noqa: BLE001
        return None


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    return platform.processor() or platform.machine()


def _torch_info() -> dict:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False}
    import torch  # noqa: PLC0415 - optional heavy dep

    info = {"installed": True, "version": torch.__version__, "cuda": torch.cuda.is_available(),
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    if info["cuda"]:
        info["cuda_devices"] = [
            {"name": torch.cuda.get_device_name(i), "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())
        ]
    return info


def system_info() -> dict:
    s = get_settings()
    root = s.storage_root
    root.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(root)
    import cv2  # noqa: PLC0415

    torch = _torch_info()
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    recommended = "cuda" if torch.get("cuda") else "mps" if torch.get("mps") else "cpu"
    warnings = []
    if du.free < 20 * (1 << 30):
        warnings.append(f"Only {du.free / (1 << 30):.1f} GB free on the data volume; model weights and training need ~20 GB.")
    if not torch.get("installed"):
        warnings.append("PyTorch not installed: training/inference (Phase 4-5) unavailable. Install the 'ml' extra.")
    ff = ffmpeg_available()
    if not ff["ffprobe"]:
        warnings.append("ffprobe not found: using OpenCV for video metadata (brew install ffmpeg recommended).")
    return {
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                     "python": platform.python_version(), "cpu": _cpu_name(), "cpu_count": os.cpu_count(),
                     "apple_silicon": apple_silicon},
        "memory_bytes": _mem_bytes(),
        "storage": {"backend": s.storage_backend, "root": str(root), "total_bytes": du.total, "free_bytes": du.free},
        "opencv": cv2.__version__,
        "ffmpeg": ff,
        "torch": torch,
        "recommended_device": recommended,
        "warnings": warnings,
    }
