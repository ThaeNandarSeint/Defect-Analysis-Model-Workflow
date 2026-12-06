"""DashScope (Alibaba Model Studio) OpenAI-compatible endpoint."""
import time

import httpx

from app.core.config import get_settings
from app.providers.openai_compat import OpenAICompatClient, image_part  # noqa: F401 - re-export


class DashScopeClient(OpenAICompatClient):
    provider = "qwen"
    key_env = "DASHSCOPE_API_KEY"
    default_transport: httpx.BaseTransport | None = None

    def __init__(self, api_key: str | None = None, base_url: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout: float | None = None, max_retries: int | None = None, sleep=time.sleep):
        s = get_settings()
        super().__init__(api_key=api_key or s.dashscope_api_key, base_url=base_url or s.dashscope_base_url, transport=transport,
                         timeout=timeout, max_retries=max_retries, sleep=sleep)
