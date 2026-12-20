"""The provider contract every LLM backend implements.

The rest of the gateway only ever talks to `LLMProvider`, `Completion`, `StreamChunk` and
`ProviderError`. Nothing outside `app/providers/` imports an SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.schemas.request import ChatRequest


@dataclass(slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    # True when the provider did not report usage and we estimated it from text length.
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class Completion:
    text: str
    finish_reason: str | None
    usage: Usage
    model: str  # the model name as the provider reported it


@dataclass(slots=True)
class StreamChunk:
    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


class ProviderError(Exception):
    """A provider failure, normalized so callers never handle SDK-specific exceptions.

    `kind` is one of: timeout, connection, rate_limited, auth, bad_request, not_found,
    upstream_error.
    """

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        kind: str = "upstream_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.kind = kind
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        """Would trying again (or trying another provider) plausibly succeed?

        Phase 1 only reports this; Phase 2's fallback chain acts on it.
        """
        return self.kind in {"timeout", "connection", "rate_limited", "upstream_error"}

    def __repr__(self) -> str:
        return (
            f"ProviderError(provider={self.provider!r}, kind={self.kind!r}, "
            f"status_code={self.status_code!r}, message={self.message!r})"
        )


class LLMProvider(ABC):
    """One LLM backend. Implementations must raise only `ProviderError`."""

    name: str

    @abstractmethod
    async def complete(self, request: ChatRequest, model: str) -> Completion:
        """Return the whole completion at once."""

    @abstractmethod
    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        """Yield the completion piece by piece.

        Implemented as an async generator. Errors that happen before the first chunk are
        raised from the first `__anext__()`, which lets the API answer with a real HTTP error
        status instead of a broken stream. The last chunk carries `usage`.
        """

    async def aclose(self) -> None:
        """Release network resources. Called once at shutdown."""


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token for English).

    Used only when a provider does not report usage. Phase 3 replaces this with a real
    tokenizer where cost accuracy matters.
    """
    return max(1, len(text) // 4) if text else 0
