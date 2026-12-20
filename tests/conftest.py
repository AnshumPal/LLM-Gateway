"""Shared pytest fixtures. Test doubles and helpers live in tests/fakes.py."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from app.main import create_app
from app.providers.base import ProviderError
from app.providers.mock import MockProvider
from tests.fakes import BrokenProvider, RecordingProvider, make_settings


@pytest.fixture
def recording_provider() -> RecordingProvider:
    return RecordingProvider()


@pytest.fixture
def app(recording_provider):
    """The real app wired to offline providers: mock, a recording 'openai', a rate-limited 'groq'."""
    providers = {
        "mock": MockProvider("mock", latency_ms=0, token_delay_ms=0),
        "openai": recording_provider,
        "groq": BrokenProvider(ProviderError("groq", "rate limit exceeded", kind="rate_limited", status_code=429)),
    }
    return create_app(settings=make_settings(), providers=providers)


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as c:
        yield c
