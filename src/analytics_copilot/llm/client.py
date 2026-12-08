"""
llm/client.py

Thin wrapper around Groq with timing and token tracking. Same Protocol-based
design as the eval harness project, so the rest of the codebase can swap
backends (Groq, OpenAI, Ollama, fake-for-tests) without changes.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """Result of one LLM call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    model: str
    cached_prompt_tokens: int = 0  # prompt tokens served from the provider's prompt cache


@runtime_checkable
class LLMClient(Protocol):
    """Any class with this signature is an LLMClient."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult: ...


class GroqClient:
    """Concrete LLMClient backed by Groq's hosted models."""

    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv()
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")
        self._client = Groq(api_key=key)
        self.model = model or self.DEFAULT_MODEL
        # Only reasoning models (e.g. openai/gpt-oss-*) accept this parameter.
        self.reasoning_effort = reasoning_effort

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        extra: dict[str, object] = {}
        if self.reasoning_effort is not None:
            extra["reasoning_effort"] = self.reasoning_effort
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **extra,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = response.choices[0].message.content or ""
        usage = response.usage

        details = getattr(usage, "prompt_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0

        return CompletionResult(
            text=text,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=elapsed_ms,
            model=self.model,
            cached_prompt_tokens=cached,
        )


class FakeLLMClient:
    """In-memory LLMClient for tests. Returns canned responses, records calls."""

    def __init__(self, *, response: str = "OK", tokens: int = 10) -> None:
        self._response = response
        self._tokens = tokens
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return CompletionResult(
            text=self._response,
            prompt_tokens=self._tokens,
            completion_tokens=self._tokens,
            total_tokens=self._tokens * 2,
            latency_ms=0.1,
            model="fake",
        )
