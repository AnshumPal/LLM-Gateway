"""POST /v1/chat/completions: the one endpoint clients talk to."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.schemas.request import ChatRequest
from app.schemas.response import completion_body
from app.services.routing import ModelResolver
from app.services.streaming import open_stream, sse_events

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/v1/chat/completions")
async def create_chat_completion(body: ChatRequest, request: Request):
    resolver: ModelResolver = request.app.state.resolver
    request_id: str = request.state.request_id
    started = time.perf_counter()

    target, provider = resolver.resolve(body.model)
    completion_id = f"chatcmpl-{request_id}"
    created = int(time.time())
    headers = {"X-Gateway-Provider": target.provider, "X-Gateway-Model": target.model}

    if body.stream:
        # Raises ProviderError before anything is sent if the provider fails up front.
        opened = await open_stream(provider, body, target.model)
        return StreamingResponse(
            sse_events(
                opened=opened,
                request=body,
                completion_id=completion_id,
                created=created,
                model=target.model,
                provider_name=target.provider,
                request_id=request_id,
                started=started,
            ),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # stop nginx-style proxies from buffering the stream
            },
        )

    completion = await provider.complete(body, target.model)
    latency_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "chat completion request_id=%s provider=%s model=%s latency_ms=%.0f usage=%s",
        request_id,
        target.provider,
        target.model,
        latency_ms,
        completion.usage.as_dict(),
    )
    return JSONResponse(
        completion_body(
            completion_id=completion_id,
            created=created,
            model=completion.model,
            text=completion.text,
            finish_reason=completion.finish_reason,
            usage=completion.usage,
            gateway={
                "provider": target.provider,
                "route": str(target),
                "latency_ms": round(latency_ms, 1),
                "usage_estimated": completion.usage.estimated,
            },
        ),
        headers=headers,
    )
