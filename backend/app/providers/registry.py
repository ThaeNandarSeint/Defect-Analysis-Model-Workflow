"""Build providers from a project's AnnotationConfig. New providers register here."""
from app.core.config import get_settings
from app.providers.base import DetectionProvider, JudgeProvider, ProviderError
from app.providers.dashscope import DashScopeClient
from app.providers.qwen import QwenDetector, VlmJudge
from app.providers.sam3 import RemoteSamBackend, Sam3Detector, VlmRunSamBackend
from app.providers.vlmrun import VlmRunClient, VlmRunDetector
from app.schemas.configs import AnnotationConfig


def build_detector(cfg: AnnotationConfig) -> DetectionProvider:
    if cfg.provider == "qwen":
        return QwenDetector(cfg.model, coord_mode=cfg.coord_mode, max_image_side=cfg.max_image_side,
                            temperature=cfg.temperature, client=DashScopeClient())
    if cfg.provider == "vlmrun":
        return VlmRunDetector(cfg.model, method=cfg.vlmrun_method, max_image_side=cfg.max_image_side, client=VlmRunClient())
    if cfg.provider == "sam3":
        backend = (VlmRunSamBackend(cfg.model, VlmRunClient()) if cfg.sam_backend == "vlmrun"
                   else RemoteSamBackend(score_threshold=cfg.sam_score_threshold))
        return Sam3Detector(backend, max_image_side=cfg.max_image_side, score_threshold=cfg.sam_score_threshold,
                            use_aliases=cfg.sam_use_aliases, merge_iou=cfg.duplicate_iou, store_masks=cfg.store_masks)
    raise ProviderError(f"unknown annotation provider {cfg.provider!r}")


def build_judge(cfg: AnnotationConfig) -> JudgeProvider | None:
    if not cfg.judge_enabled:
        return None
    client = {"qwen": DashScopeClient, "vlmrun": VlmRunClient}.get(cfg.judge_provider)
    if client is None:
        raise ProviderError(f"unknown judge provider {cfg.judge_provider!r}")
    return VlmJudge(cfg.judge_model, client=client(), max_image_side=cfg.max_image_side, temperature=cfg.temperature)


def provider_status() -> dict:
    s = get_settings()
    return {
        "qwen": {"configured": bool(s.dashscope_api_key), "base_url": s.dashscope_base_url, "env": "DASHSCOPE_API_KEY"},
        "vlmrun": {"configured": bool(s.vlmrun_api_key) or s.vlmrun_allow_anonymous, "base_url": s.vlmrun_gateway_url,
                   "env": "VLMRUN_API_KEY", "anonymous": not s.vlmrun_api_key and s.vlmrun_allow_anonymous},
        "sam3_remote": {"configured": bool(s.sam_remote_url), "base_url": s.sam_remote_url or "", "env": "SAM_REMOTE_URL"},
    }


def missing_credentials(cfg: AnnotationConfig) -> list[str]:
    st = provider_status()
    need = {"qwen": "qwen", "vlmrun": "vlmrun", "sam3": "vlmrun" if cfg.sam_backend == "vlmrun" else "sam3_remote"}[cfg.provider]
    missing = [st[need]["env"]] if not st[need]["configured"] else []
    if cfg.judge_enabled and not st[cfg.judge_provider]["configured"]:
        missing.append(st[cfg.judge_provider]["env"])
    return sorted(set(missing))
