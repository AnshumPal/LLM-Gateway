"""Builds the set of providers this gateway instance can use, from settings."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.providers.base import LLMProvider
from app.providers.mock import MockProvider
from app.providers.openai_compatible import OpenAICompatibleProvider

logger = logging.getLogger(__name__)

# Every provider name the gateway knows how to build, configured or not. Used to tell
# "you asked for a provider that doesn't exist" (404) from "it exists but isn't set up" (503).
KNOWN_PROVIDERS = frozenset({"openai", "groq", "local", "mock"})


def build_providers(settings: Settings) -> dict[str, LLMProvider]:
    # Each SDK takes its own Timeout class (openai>=3 ships its own HTTP stack, `httpx2`;
    # groq still uses `httpx`), so build the timeout with the SDK's re-export.
    def timeout_for(sdk):
        return sdk.Timeout(settings.request_timeout_s, connect=settings.connect_timeout_s)

    providers: dict[str, LLMProvider] = {}

    if settings.openai_api_key:
        import openai

        providers["openai"] = OpenAICompatibleProvider(
            "openai",
            openai.AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                timeout=timeout_for(openai),
                max_retries=settings.provider_max_retries,
            ),
        )

    if settings.groq_api_key:
        import groq

        providers["groq"] = OpenAICompatibleProvider(
            "groq",
            groq.AsyncGroq(
                api_key=settings.groq_api_key,
                timeout=timeout_for(groq),
                max_retries=settings.provider_max_retries,
            ),
            request_stream_usage=False,  # Groq puts stream usage in x_groq.usage
        )

    if settings.local_enabled:
        import openai

        providers["local"] = OpenAICompatibleProvider(
            "local",
            openai.AsyncOpenAI(
                api_key=settings.local_api_key,
                base_url=settings.local_base_url,
                timeout=timeout_for(openai),
                max_retries=settings.provider_max_retries,
            ),
        )

    if settings.mock_enabled:
        providers["mock"] = MockProvider("mock", latency_ms=settings.mock_latency_ms)

    logger.info("providers configured: %s", ", ".join(sorted(providers)) or "none")
    return providers
