"""Builds response payloads in OpenAI's exact wire format."""

from __future__ import annotations

import json
from typing import Any

from app.providers.base import Usage


def completion_body(
    *,
    completion_id: str,
    created: int,
    model: str,
    text: str,
    finish_reason: str | None,
    usage: Usage,
    gateway: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": usage.as_dict(),
        # Extra, gateway-specific metadata. OpenAI SDKs ignore unknown fields.
        "x_gateway": gateway,
    }


def chunk_body(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
    }


def usage_chunk_body(*, completion_id: str, created: int, model: str, usage: Usage) -> dict[str, Any]:
    # OpenAI sends usage as a final chunk with an empty `choices` list, and only when the
    # client asked for it with stream_options.include_usage. Clients that index choices[0]
    # on every chunk would break otherwise, so we follow the same rule.
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage.as_dict(),
    }


def sse(data: dict[str, Any] | str) -> str:
    """One Server-Sent Event. `data:` line + blank line terminator."""
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {payload}\n\n"


SSE_DONE = sse("[DONE]")
