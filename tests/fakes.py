"""Test doubles and helpers shared by the test suites. Fixtures live in conftest.py."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from app.core.config import Settings
from app.providers.base import Completion, LLMProvider, ProviderError, StreamChunk, Usage
from app.schemas.request import ChatRequest


class RecordingProvider(LLMProvider):
    """A scripted provider that records its calls and whether its stream was closed."""

    def __init__(self, name: str = "openai", words: list[str] | None = None) -> None:
        self.name = name
        self.words = words or ["one", "two", "three", "four"]
        self.stream_closed = False
        self.calls: list[tuple[str, ChatRequest]] = []

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        self.calls.append((model, request))
        return Completion(
            text=" ".join(self.words),
            finish_reason="stop",
            usage=Usage(prompt_tokens=7, completion_tokens=len(self.words)),
            model=f"{model}-2026",
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        self.calls.append((model, request))
        try:
            for word in self.words:
                yield StreamChunk(delta=word + " ")
            yield StreamChunk(finish_reason="stop", usage=Usage(7, len(self.words)))
        finally:
            self.stream_closed = True


class BrokenProvider(LLMProvider):
    """Always fails with the given error, before producing anything."""

    def __init__(self, error: ProviderError, name: str = "groq") -> None:
        self.name = name
        self.error = error

    async def complete(self, request, model):
        raise self.error

    async def stream(self, request, model):
        raise self.error
        yield  # pragma: no cover  (makes this an async generator)


def make_settings(**overrides) -> Settings:
    """Settings for tests: ignores .env, only the offline mock provider enabled."""
    base = dict(
        _env_file=None,
        openai_api_key=None,
        groq_api_key=None,
        local_enabled=False,
        mock_enabled=True,
        mock_latency_ms=0,
        default_model="mock",
        log_level="WARNING",
    )
    base.update(overrides)
    return Settings(**base)


def parse_sse(text: str) -> list:
    """Return each SSE event's data: parsed JSON, or the raw string (e.g. "[DONE]")."""
    events = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: "), block
        data = block[len("data: "):]
        events.append(data if data == "[DONE]" else json.loads(data))
    return events
