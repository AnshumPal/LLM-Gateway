"""An offline provider with predictable behaviour.

It exists so the gateway can be developed, tested, demoed and load-tested without API keys or
spend. The model name selects the behaviour:

    mock/echo-1          answers "Echo: <last user message>"
    mock/fail            fails before the first token (HTTP-level error)
    mock/fail-midstream  streams a few tokens, then fails
    mock/rate-limited    fails like a provider returning 429
    mock/slow            waits 10x the configured latency first

Phase 2 uses the failure models to prove fallback; Phase 5 uses echo-1 to benchmark the
gateway's own overhead.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from app.providers.base import (
    Completion,
    LLMProvider,
    ProviderError,
    StreamChunk,
    Usage,
    estimate_tokens,
)
from app.schemas.request import ChatRequest


class MockProvider(LLMProvider):
    def __init__(self, name: str = "mock", *, latency_ms: int = 50, token_delay_ms: int = 5) -> None:
        self.name = name
        self._latency = latency_ms / 1000
        self._token_delay = token_delay_ms / 1000

    def _answer(self, request: ChatRequest) -> str:
        last_user = next(
            (m.text() for m in reversed(request.messages) if m.role == "user"), ""
        )
        return f"Echo: {last_user}"

    def _usage(self, request: ChatRequest, text: str) -> Usage:
        return Usage(
            prompt_tokens=estimate_tokens(request.prompt_text()),
            completion_tokens=estimate_tokens(text),
            estimated=True,
        )

    async def _before_first_token(self, model: str) -> None:
        await asyncio.sleep(self._latency * (10 if model == "slow" else 1))
        if model == "fail":
            raise ProviderError(self.name, "simulated outage", kind="upstream_error", status_code=503)
        if model == "rate-limited":
            raise ProviderError(self.name, "simulated rate limit", kind="rate_limited", status_code=429)

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        await self._before_first_token(model)
        if model == "fail-midstream":
            raise ProviderError(self.name, "simulated failure", kind="upstream_error", status_code=500)
        text = self._answer(request)
        return Completion(text=text, finish_reason="stop", usage=self._usage(request, text), model=model)

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        await self._before_first_token(model)
        text = self._answer(request)
        words = text.split(" ")
        for i, word in enumerate(words):
            if model == "fail-midstream" and i == 2:
                raise ProviderError(self.name, "simulated mid-stream failure", status_code=500)
            yield StreamChunk(delta=word if i == 0 else f" {word}")
            if self._token_delay:
                await asyncio.sleep(self._token_delay)
        yield StreamChunk(finish_reason="stop", usage=self._usage(request, text))
