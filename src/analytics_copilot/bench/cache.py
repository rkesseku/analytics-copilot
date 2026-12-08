"""
bench/cache.py

Disk cache in front of an LLM client, plus retry with back-off for rate limits.

Every response is stored as JSON under a key built from the model name and the
exact request (system prompt, user prompt, temperature, max_tokens, reasoning
effort). Re-running the benchmark therefore costs no API calls, and the
committed cache lets anyone reproduce the reported numbers offline.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from analytics_copilot.llm.client import CompletionResult, LLMClient


class CacheMissError(LookupError):
    """Raised in offline mode when a request is not in the cache."""


def request_key(model: str, **request: Any) -> str:
    payload = json.dumps({"model": model, **request}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class CachedLLMClient:
    """LLMClient that answers from disk when it can and calls `inner` otherwise.

    With `inner=None` the client is offline: a cache miss raises CacheMissError.
    The attribute `last_from_cache` tells the caller whether the most recent
    call was served from disk.
    """

    def __init__(
        self,
        *,
        model: str,
        cache_dir: str | Path,
        inner: LLMClient | None = None,
        reasoning_effort: str | None = None,
        max_wait_s: float = 24 * 3600,
        log: bool = True,
    ) -> None:
        self.model = model
        self._dir = Path(cache_dir) / _slug(model)
        self._inner = inner
        self._reasoning_effort = reasoning_effort
        self._max_wait_s = max_wait_s
        self._log = log
        self._lock = threading.Lock()
        self.last_from_cache = False
        self.api_calls = 0

    def _path(self, key: str) -> Path:
        return self._dir / key[:2] / f"{key}.json"

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> CompletionResult:
        key = request_key(
            self.model,
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=self._reasoning_effort,
        )
        path = self._path(key)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.last_from_cache = True
            return CompletionResult(**data["completion"])
        if self._inner is None:
            raise CacheMissError(f"No cached response for {self.model} request {key[:12]}.")

        result = self._call_with_retry(system, user, temperature, max_tokens)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "key": key,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completion": {
                "text": result.text,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "latency_ms": round(result.latency_ms, 1),
                "model": result.model,
                "cached_prompt_tokens": result.cached_prompt_tokens,
            },
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        self.last_from_cache = False
        self.api_calls += 1
        return result

    def _call_with_retry(
        self, system: str, user: str, temperature: float, max_tokens: int
    ) -> CompletionResult:
        assert self._inner is not None
        waited = 0.0
        transient_failures = 0
        while True:
            try:
                return self._inner.complete(
                    system=system, user=user, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:
                name = type(exc).__name__
                if name == "RateLimitError":
                    delay = (_retry_after_seconds(exc) or 20.0) + random.uniform(1, 5)
                elif name in {"APIConnectionError", "APITimeoutError", "InternalServerError"}:
                    transient_failures += 1
                    if transient_failures > 6:
                        raise
                    delay = min(300.0, 10.0 * 2**transient_failures)
                else:
                    raise
                waited += delay
                if waited > self._max_wait_s:
                    raise
                if self._log:
                    print(f"[{self.model}] {name}; sleeping {delay:.0f}s", file=sys.stderr)
                time.sleep(delay)
