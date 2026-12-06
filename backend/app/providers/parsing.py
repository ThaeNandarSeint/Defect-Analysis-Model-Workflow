"""Lenient extraction of JSON from LLM text (code fences, prose around it, trailing commas)."""
import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    if not isinstance(text, str):
        raise ValueError("model returned no text content")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for c in candidates:
        c = c.strip()
        # Try the outermost structure first: whichever bracket opens earliest.
        pairs = sorted((("[", "]"), ("{", "}")), key=lambda oc: (c.find(oc[0]) == -1, c.find(oc[0])))
        for opener, closer in pairs:
            start, end = c.find(opener), c.rfind(closer)
            if start == -1 or end <= start:
                continue
            chunk = c[start:end + 1]
            for attempt in (chunk, re.sub(r",\s*([\]}])", r"\1", chunk)):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue
    raise ValueError("no JSON found in model output")


def normalize_label(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return " ".join(s.split())


def build_label_index(classes) -> dict[str, str]:
    """name/alias (and naive singular/plural forms) -> class id."""
    idx: dict[str, str] = {}
    for c in classes:
        for term in [c.name, *c.aliases]:
            n = normalize_label(term)
            if not n:
                continue
            for form in {n, n.rstrip("s"), n + "s", n + "es"}:
                idx.setdefault(form, c.id)
    return idx


def match_label(label: str, index: dict[str, str]) -> str | None:
    n = normalize_label(label or "")
    return index.get(n) or index.get(n.rstrip("s"))
