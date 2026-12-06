"""Video probing and frame sampling.

OpenCV's wheel bundles FFmpeg decoders, so extraction works without a system FFmpeg.
When `ffprobe` is on PATH we prefer it for metadata (more reliable duration/codec).
"""
import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    duration_s: float | None
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    codec: str | None


def ffmpeg_available() -> dict[str, str | None]:
    return {"ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe")}


def _probe_ffprobe(path: Path) -> VideoInfo | None:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        data = json.loads(out)
        st = (data.get("streams") or [{}])[0]
        num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else None
        duration = float(data.get("format", {}).get("duration") or 0) or None
        nb = st.get("nb_frames")
        frames = int(nb) if nb and nb.isdigit() else (int(duration * fps) if duration and fps else None)
        return VideoInfo(duration, fps or None, frames, st.get("width"), st.get("height"), st.get("codec_name"))
    except Exception as e:  # noqa: BLE001 - fall back to OpenCV
        log.warning("ffprobe failed, falling back to OpenCV", extra={"path": str(path), "error": str(e)})
        return None


def _probe_cv2(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("unreadable or unsupported video")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        if fps is not None and (fps != fps or fps <= 0 or fps > 1000):  # NaN / junk
            fps = None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or None
        ok, _ = cap.read()
        if not ok:
            raise ValueError("video has no decodable frames")
        duration = n / fps if n and fps else None
        return VideoInfo(duration, fps, n, w, h, codec)
    finally:
        cap.release()


def probe(path: Path) -> VideoInfo:
    info = _probe_ffprobe(path)
    cv = _probe_cv2(path)  # always run: proves OpenCV can actually decode it
    if info is None:
        return cv
    return VideoInfo(
        info.duration_s or cv.duration_s, info.fps or cv.fps, info.frame_count or cv.frame_count,
        info.width or cv.width, info.height or cv.height, info.codec or cv.codec,
    )


def first_frame(path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


@dataclass
class SampledFrame:
    index: int
    time_s: float
    image: np.ndarray


def sample_frames(path: Path, interval_s: float, start_s: float = 0.0, end_s: float | None = None) -> Iterator[SampledFrame]:
    """Sequentially decode, yielding one frame per `interval_s`.

    Uses grab() for skipped frames (demux only, no colour conversion) which is far more
    reliable than random seeking across codecs, and still fast.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("unreadable or unsupported video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps == fps and 0 < fps <= 1000 else None
    next_t = start_s
    idx = -1
    try:
        while True:
            if not cap.grab():
                break
            idx += 1
            t = idx / fps if fps else (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
            if end_s is not None and t > end_s:
                break
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            yield SampledFrame(idx, round(t, 4), frame)
            # Advance on a fixed grid so drift doesn't accumulate.
            while next_t <= t + 1e-6:
                next_t += interval_s
    finally:
        cap.release()
