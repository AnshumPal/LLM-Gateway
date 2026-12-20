"""One adapter for every backend that speaks the OpenAI Chat Completions API.

OpenAI, Groq and Ollama all expose the same request/response shape, and the official
`openai` and `groq` SDKs share the same client surface (`client.chat.completions.create`).
So a single class, given a different SDK client, covers all three.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import openai

from app.providers.base import (
    Completion,
    LLMProvider,
    ProviderError,
    StreamChunk,
    Usage,
    estimate_tokens,
)
from app.schemas.request import ChatRequest

try:  # groq is a hard dependency, but keep error mapping working without it
    import groq

    _TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (openai.APITimeoutError, groq.APITimeoutError)
    _CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
        openai.APIConnectionError,
        groq.APIConnectionError,
    )
    _STATUS_ERRORS: tuple[type[BaseException], ...] = (openai.APIStatusError, groq.APIStatusError)
except ImportError:  # pragma: no cover
    _TIMEOUT_ERRORS = (openai.APITimeoutError,)
    _CONNECTION_ERRORS = (openai.APIConnectionError,)
    _STATUS_ERRORS = (openai.APIStatusError,)

# Raw transport errors, in case one escapes an SDK unwrapped. openai>=3 uses `httpx2`.
_RAW_TIMEOUTS: tuple[type[BaseException], ...] = (httpx.TimeoutException, asyncio.TimeoutError)
_RAW_TRANSPORT: tuple[type[BaseException], ...] = (httpx.TransportError,)
try:
    import httpx2

    _RAW_TIMEOUTS += (httpx2.TimeoutException,)
    _RAW_TRANSPORT += (httpx2.TransportError,)
except ImportError:  # pragma: no cover - older openai SDKs use httpx
    pass

logger = logging.getLogger(__name__)


def _kind_for_status(status: int) -> str:
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    if status in (400, 413, 422):
        return "bad_request"
    if status == 408:
        return "timeout"
    return "upstream_error"


def map_error(provider: str, exc: BaseException) -> ProviderError:
    """Translate any SDK / transport exception into a ProviderError."""
    if isinstance(exc, ProviderError):
        return exc
    # Order matters: the SDKs' timeout errors subclass their connection errors.
    if isinstance(exc, (*_TIMEOUT_ERRORS, *_RAW_TIMEOUTS)):
        return ProviderError(provider, "provider timed out", kind="timeout")
    if isinstance(exc, _STATUS_ERRORS):
        status = getattr(exc, "status_code", None) or 502
        message = getattr(exc, "message", None) or str(exc)
        return ProviderError(provider, message, kind=_kind_for_status(status), status_code=status)
    if isinstance(exc, (*_CONNECTION_ERRORS, *_RAW_TRANSPORT)):
        return ProviderError(provider, "could not connect to provider", kind="connection")
    return ProviderError(provider, f"unexpected provider error: {exc!r}")


def _usage(raw: Any) -> Usage | None:
    if raw is None:
        return None
    prompt = getattr(raw, "prompt_tokens", None)
    completion = getattr(raw, "completion_tokens", None)
    if prompt is None or completion is None:
        return None
    return Usage(prompt_tokens=prompt, completion_tokens=completion)


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, name: str, client: Any, *, request_stream_usage: bool = True) -> None:
        """
        name: the provider prefix clients use, e.g. "groq" in "groq/llama-3.1-8b-instant".
        client: an `openai.AsyncOpenAI` or `groq.AsyncGroq` instance.
        request_stream_usage: send `stream_options={"include_usage": true}` so the final
            stream chunk carries token usage. Groq reports usage in `x_groq.usage` instead.
        """
        self.name = name
        self._client = client
        self._request_stream_usage = request_stream_usage

    def _params(self, request: ChatRequest, model: str) -> dict[str, Any]:
        return {
            "model": model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            **request.sampling_params(),
        }

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        try:
            response = await self._client.chat.completions.create(**self._params(request, model))
        except Exception as exc:
            raise map_error(self.name, exc) from exc

        choice = response.choices[0] if response.choices else None
        text = (choice.message.content if choice and choice.message else None) or ""
        usage = _usage(getattr(response, "usage", None)) or Usage(
            prompt_tokens=estimate_tokens(request.prompt_text()),
            completion_tokens=estimate_tokens(text),
            estimated=True,
        )
        return Completion(
            text=text,
            finish_reason=choice.finish_reason if choice else None,
            usage=usage,
            model=getattr(response, "model", None) or model,
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        params = self._params(request, model)
        params["stream"] = True
        if self._request_stream_usage:
            params["stream_options"] = {"include_usage": True}

        try:
            upstream = await self._client.chat.completions.create(**params)
        except Exception as exc:
            raise map_error(self.name, exc) from exc

        completion_text_len = 0
        saw_usage = False
        try:
            async for chunk in upstream:
                usage = _usage(getattr(chunk, "usage", None)) or _usage(
                    getattr(getattr(chunk, "x_groq", None), "usage", None)
                )
                delta, finish_reason = "", None
                if chunk.choices:
                    choice = chunk.choices[0]
                    delta = (choice.delta.content if choice.delta else None) or ""
                    finish_reason = choice.finish_reason
                saw_usage = saw_usage or usage is not None
                completion_text_len += len(delta)
                # Skip empty keep-alive / role-only chunks: the first chunk we yield is the
                # first real token, which keeps time-to-first-token honest.
                if delta or finish_reason or usage:
                    yield StreamChunk(delta=delta, finish_reason=finish_reason, usage=usage)
        except Exception as exc:
            raise map_error(self.name, exc) from exc
        finally:
            # Runs on normal end, on error, and when the client disconnects (aclose()):
            # closing the upstream HTTP response stops the provider generating tokens we'd
            # still be billed for.
            with contextlib.suppress(Exception):
                await upstream.close()

        if not saw_usage:
            yield StreamChunk(
                usage=Usage(
                    prompt_tokens=estimate_tokens(request.prompt_text()),
                    completion_tokens=max(1, completion_text_len // 4) if completion_text_len else 0,
                    estimated=True,
                )
            )

    async def aclose(self) -> None:
        with contextlib.suppress(Exception):
            await self._client.close()
