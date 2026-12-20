"""Optional live tests against real providers.

Skipped unless LIVE_TESTS=1. Each provider is skipped individually when its credentials (or,
for the local model, a reachable server) are missing. They cost a few tokens per run.
"""

import os

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app
from tests.fakes import parse_sse

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("LIVE_TESTS") != "1", reason="set LIVE_TESTS=1 to run live tests"),
]

PROMPT = [{"role": "user", "content": "Reply with exactly the word: pong"}]


def _local_reachable(base_url: str) -> bool:
    try:
        return httpx.get(base_url.rstrip("/") + "/models", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def _cases():
    s = Settings()
    yield pytest.param("smart", marks=pytest.mark.skipif(not s.openai_api_key, reason="no OPENAI_API_KEY"), id="openai")
    yield pytest.param("fast", marks=pytest.mark.skipif(not s.groq_api_key, reason="no GROQ_API_KEY"), id="groq")
    yield pytest.param(
        "local",
        marks=pytest.mark.skipif(not _local_reachable(s.local_base_url), reason="local model server not reachable"),
        id="local",
    )


@pytest.fixture
async def live_client():
    app = create_app(settings=Settings())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw", timeout=60) as c:
        yield c


@pytest.mark.parametrize("model", list(_cases()))
async def test_live_non_streaming(live_client, model):
    r = await live_client.post("/v1/chat/completions", json={"model": model, "messages": PROMPT, "max_tokens": 10})
    assert r.status_code == 200, r.text
    assert "pong" in r.json()["choices"][0]["message"]["content"].lower()


@pytest.mark.parametrize("model", list(_cases()))
async def test_live_streaming(live_client, model):
    r = await live_client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": PROMPT, "max_tokens": 10, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert r.status_code == 200, r.text
    events = parse_sse(r.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if isinstance(e, dict) and e["choices"])
    assert "pong" in text.lower()
