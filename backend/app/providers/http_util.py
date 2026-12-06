"""POST with retries: exponential backoff + jitter, honoring Retry-After (VLM Run sends it on every 429/503)."""
import random
import time
from dataclasses import dataclass

import httpx

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


@dataclass
class PostResult:
    ok: bool
    status: int | None
    data: dict | None
    error: str | None


def _body(r: httpx.Response) -> dict:
    try:
        d = r.json()
        return d if isinstance(d, dict) else {"data": d}
    except ValueError:
        return {"text": r.text[:2000]}


def post_json(http: httpx.Client, url: str, body: dict, headers: dict, max_retries: int, sleep=time.sleep) -> PostResult:
    last = PostResult(False, None, None, "unknown error")
    for attempt in range(max_retries + 1):
        retry_after = None
        try:
            r = http.post(url, json=body, headers=headers)
        except httpx.TransportError as e:
            last = PostResult(False, None, None, f"transport error: {e}")
        else:
            if r.status_code == 200:
                return PostResult(True, 200, _body(r), None)
            data = _body(r)
            last = PostResult(False, r.status_code, data, f"HTTP {r.status_code}: {str(data)[:300]}")
            try:
                retry_after = float(r.headers.get("retry-after", ""))
            except ValueError:
                pass
            if r.status_code not in RETRYABLE:
                return last
        if attempt < max_retries:
            sleep(min(60.0, max((2 ** attempt) + random.random(), retry_after or 0.0)))
    return last
