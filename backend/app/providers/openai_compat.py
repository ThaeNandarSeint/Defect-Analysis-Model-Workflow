"""Shared client for OpenAI-compatible chat endpoints (DashScope, VLM Run gateway). No SDK dependency."""
import base64
import json
import time

import httpx
import numpy as np

from app.core.config import get_settings
from app.providers.base import Exchange, ProviderError
from app.providers.http_util import post_json
from app.services.imaging import encode_jpeg


def image_part(img: np.ndarray, quality: int = 90) -> dict:
    b64 = base64.b64encode(encode_jpeg(img, quality)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


class OpenAICompatClient:
    provider = "openai_compat"
    key_env = "API_KEY"
    # Test seam: tests install an httpx.MockTransport on the concrete subclass.
    default_transport: httpx.BaseTransport | None = None

    def __init__(self, *, api_key: str | None, base_url: str, transport: httpx.BaseTransport | None = None,
                 timeout: float | None = None, max_retries: int | None = None, sleep=time.sleep, allow_anonymous: bool = False):
        s = get_settings()
        if not api_key and not allow_anonymous:
            raise ProviderError(f"{self.key_env} is not set (add it to .env or the environment)")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = s.provider_max_retries if max_retries is None else max_retries
        self._sleep = sleep
        self._http = httpx.Client(timeout=timeout or s.provider_timeout_seconds, transport=transport or type(self).default_transport)

    def complete(self, *, model: str, content: list[dict], system: str | None = None, temperature: float | None = None,
                 extra_body: dict | None = None, log_request: dict | None = None) -> tuple[str, Exchange]:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"model": model, "messages": messages, **(extra_body or {})}
        if temperature is not None:
            body["temperature"] = temperature
        # Persisted request: everything except image bytes and credentials.
        sent_imgs = [p for p in content if p.get("type") == "image_url"]
        ex = Exchange(provider=self.provider, model=model, request={
            **(log_request or {}), "endpoint": f"{self.base_url}/chat/completions", "model": model, "temperature": temperature,
            "system": system, "prompt": "\n".join(p.get("text", "") for p in content if p.get("type") == "text"),
            "extra_body": extra_body or {}, "n_images": len(sent_imgs),
        })
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.monotonic()
        res = post_json(self._http, f"{self.base_url}/chat/completions", body, headers, self.max_retries, self._sleep)
        ex.latency_ms = int((time.monotonic() - t0) * 1000)
        ex.response = res.data
        if not res.ok:
            ex.error = res.error
            raise ProviderError(f"{self.provider} request failed: {res.error}", ex)
        ex.usage = (res.data or {}).get("usage")
        try:
            msg = res.data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            ex.error = "unexpected response shape"
            raise ProviderError(ex.error, ex) from e
        if isinstance(msg, list):  # content parts
            msg = "".join(p.get("text", "") for p in msg if isinstance(p, dict))
        elif isinstance(msg, dict):  # some gateways return the JSON object directly
            msg = json.dumps(msg)
        return msg, ex

    def chat(self, *, model: str, system: str, image: np.ndarray, text: str, temperature: float, log_request: dict,
             extra_body: dict | None = None) -> tuple[str, Exchange]:
        """One image + one instruction, the shape used by VLM detectors and judges."""
        return self.complete(model=model, system=system, temperature=temperature, extra_body=extra_body,
                             content=[image_part(image), {"type": "text", "text": text}],
                             log_request={**log_request, "image_sent": {"w": int(image.shape[1]), "h": int(image.shape[0])}})
