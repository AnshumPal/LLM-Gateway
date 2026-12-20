"""Server-Sent Events streaming.

The key design point is *where* errors can be reported:

  1. Before the first token, nothing has been sent yet. `open_stream()` waits for the first
     chunk, so a failure here is raised as a normal exception and becomes a proper HTTP
     error status (429, 502, 504, ...). This is also the only moment a request can safely
     move to another provider, which is exactly where Phase 2's fallback plugs in.
  2. After the first token, the 200 status and some text are already on the wire. A failure
     is reported in-band as an SSE `error` event and the stream ends without `[DONE]`, which
     OpenAI SDKs surface as an exception.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.core.errors import error_body, provider_error_body
from app.schemas.response import SSE_DONE, chunk_body, sse, usage_chunk_body
from app.providers.base import LLMProvider, ProviderError, StreamChunk, Usage
from app.schemas.request import ChatRequest

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OpenedStream:
    first: StreamChunk | None  # None when the provider finished without producing anything
    rest: AsyncIterator[StreamChunk]
    time_to_first_chunk_s: float


async def open_stream(provider: LLMProvider, request: ChatRequest, model: str) -> OpenedStream:
    """Start the provider stream and wait for its first chunk. Raises ProviderError."""
    started = time.perf_counter()
    chunks = provider.stream(request, model)
    try:
        first = await anext(chunks)
    except StopAsyncIteration:
        first = None
    except BaseException:
        with contextlib.suppress(Exception):
            await chunks.aclose()
        raise
    return OpenedStream(first=first, rest=chunks, time_to_first_chunk_s=time.perf_counter() - started)


async def sse_events(
    *,
    opened: OpenedStream,
    request: ChatRequest,
    completion_id: str,
    created: int,
    model: str,
    provider_name: str,
    request_id: str,
    started: float,
) -> AsyncIterator[str]:
    """Translate provider chunks into OpenAI-format SSE lines."""
    usage: Usage | None = None
    finish_reason: str | None = None
    completion_chars = 0
    status = "ok"

    def chunk(**kwargs: object) -> str:
        return sse(chunk_body(completion_id=completion_id, created=created, model=model, **kwargs))

    def consume(item: StreamChunk) -> str | None:
        nonlocal usage, finish_reason, completion_chars
        if item.usage is not None:
            usage = item.usage
        if item.finish_reason:
            finish_reason = item.finish_reason
        if item.delta:
            completion_chars += len(item.delta)
            return chunk(delta={"content": item.delta})
        return None

    try:
        # OpenAI's first chunk announces the role with empty content.
        yield chunk(delta={"role": "assistant", "content": ""})
        if opened.first is not None and (line := consume(opened.first)):
            yield line
        async for item in opened.rest:
            if line := consume(item):
                yield line

        yield chunk(finish_reason=finish_reason or "stop")
        if request.wants_stream_usage and usage is not None:
            yield sse(usage_chunk_body(completion_id=completion_id, created=created, model=model, usage=usage))
        yield SSE_DONE
    except ProviderError as exc:
        status = f"error:{exc.kind}"
        yield sse(provider_error_body(exc))
    except Exception as exc:  # never let a bug kill the connection without telling the client
        status = "error:internal"
        logger.exception("stream failed request_id=%s", request_id)
        yield sse(error_body(f"internal error: {type(exc).__name__}", "server_error", "internal_error"))
    except BaseException:
        # GeneratorExit / CancelledError: the client went away. Closing `opened.rest` below
        # closes the upstream connection so the provider stops generating.
        status = "client_disconnected"
        raise
    finally:
        with contextlib.suppress(Exception):
            await opened.rest.aclose()
        logger.info(
            "chat stream request_id=%s provider=%s model=%s status=%s ttft_ms=%.0f total_ms=%.0f "
            "completion_chars=%d usage=%s",
            request_id,
            provider_name,
            model,
            status,
            opened.time_to_first_chunk_s * 1000,
            (time.perf_counter() - started) * 1000,
            completion_chars,
            usage.as_dict() if usage else None,
        )
