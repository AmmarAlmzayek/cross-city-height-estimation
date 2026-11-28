"""One chat call to an LLM backend, with fixed settings (docs/llm_edit_plan.md).

Backends:
- "zai": z.ai GLM API (OpenAI-compatible chat completions), key in ZAI_API_KEY.
  Model glm-5.3 (always reasons), reasoning_effort fixed, JSON mode.
- "anthropic": Claude through the official SDK (pip install anthropic), key from
  ANTHROPIC_API_KEY or an `ant auth login` profile. Model claude-opus-5-5,
  adaptive thinking, effort fixed.
The key is read from the environment only; it is never logged or stored.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

ZAI_URL = "https://api.z.ai/api/paas/v4/chat/completions"
DEFAULTS = {"zai": "glm-5.3", "anthropic": "claude-opus-5-5"}
EFFORT = "high"


def chat(backend: str, model: str, system: str, messages: list[dict], retries: int = 4) -> dict:
    """messages: [{"role": "user"|"assistant", "content": str}, ...].
    Returns {"text", "usage", "raw_id"}."""
    for attempt in range(retries + 1):
        try:
            return _zai(model, system, messages) if backend == "zai" else _anthropic(model, system, messages)
        except _Retryable as e:
            if attempt == retries:
                raise RuntimeError(f"LLM call failed after {retries + 1} tries: {e}") from None
            time.sleep(min(60, 5 * 2 ** attempt))


class _Retryable(Exception):
    pass


def _zai(model, system, messages):
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        raise RuntimeError("ZAI_API_KEY is not set in this environment")
    body = {"model": model, "messages": [{"role": "system", "content": system}] + messages,
            "thinking": {"type": "enabled"}, "reasoning_effort": EFFORT,
            "response_format": {"type": "json_object"}, "max_tokens": 32000, "stream": False}
    req = urllib.request.Request(ZAI_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:500]
        if e.code in (408, 409, 429) or e.code >= 500:
            raise _Retryable(f"HTTP {e.code}: {msg}")
        raise RuntimeError(f"z.ai HTTP {e.code}: {msg}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise _Retryable(str(e))
    ch = d["choices"][0]
    return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
            "usage": d.get("usage"), "raw_id": d.get("id"), "model": d.get("model", model)}


def _anthropic(model, system, messages):
    import anthropic

    client = anthropic.Anthropic()
    try:
        with client.messages.stream(model=model, max_tokens=64000, system=system, messages=messages,
                                    thinking={"type": "adaptive"}, output_config={"effort": EFFORT}) as s:
            m = s.get_final_message()
    except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
        raise _Retryable(str(e))
    text = "".join(b.text for b in m.content if b.type == "text")
    return {"text": text, "finish_reason": m.stop_reason, "usage": m.usage.to_dict(), "raw_id": m.id,
            "model": m.model}
