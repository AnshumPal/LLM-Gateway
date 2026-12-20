"""End-to-end tests of the HTTP API, in-process (no network, no API keys)."""

import httpx
import openai
import pytest

from app.schemas.request import ChatRequest
from app.schemas.response import SSE_DONE
from app.services.streaming import open_stream, sse_events
from tests.fakes import RecordingProvider, parse_sse

HELLO = [{"role": "user", "content": "hello gateway"}]


async def test_non_streaming_completion(client):
    r = await client.post("/v1/chat/completions", json={"model": "mock", "messages": HELLO})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Echo: hello gateway"}
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    assert body["x_gateway"]["provider"] == "mock"
    assert r.headers["x-gateway-provider"] == "mock"
    assert body["id"] == f"chatcmpl-{r.headers['x-request-id']}"


async def test_explicit_provider_receives_the_right_model(client, recording_provider):
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-4o-mini", "messages": HELLO, "temperature": 0},
    )
    assert r.status_code == 200
    model, request = recording_provider.calls[0]
    assert model == "gpt-4o-mini"
    assert request.sampling_params() == {"temperature": 0}
    assert r.json()["model"] == "gpt-4o-mini-2026"  # model name as the provider reported it


async def test_streaming_completion(client):
    r = await client.post("/v1/chat/completions", json={"model": "mock", "messages": HELLO, "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)

    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events[1:-1])
    assert text == "Echo: hello gateway"
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1] == "[DONE]"
    assert all(e["object"] == "chat.completion.chunk" for e in events[:-1])
    assert not any("usage" in e for e in events[:-1])  # not requested


async def test_streaming_usage_chunk_when_requested(client):
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "mock", "messages": HELLO, "stream": True, "stream_options": {"include_usage": True}},
    )
    events = parse_sse(r.text)
    usage_event = events[-2]
    assert usage_event["choices"] == []
    assert usage_event["usage"]["completion_tokens"] > 0


async def test_provider_failure_before_first_token_is_a_real_http_error(client):
    r = await client.post("/v1/chat/completions", json={"model": "mock/fail", "messages": HELLO, "stream": True})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "provider_error"
    assert r.json()["error"]["provider"] == "mock"


async def test_provider_rate_limit_maps_to_429(client):
    r = await client.post("/v1/chat/completions", json={"model": "groq/llama", "messages": HELLO})
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "provider_rate_limited"
    assert r.json()["error"]["upstream_status"] == 429


async def test_failure_mid_stream_is_an_sse_error_event_without_done(client):
    r = await client.post(
        "/v1/chat/completions", json={"model": "mock/fail-midstream", "messages": HELLO, "stream": True}
    )
    assert r.status_code == 200  # headers were already sent
    events = parse_sse(r.text)
    assert "error" in events[-1]
    assert events[-1]["error"]["code"] == "provider_error"
    assert "[DONE]" not in events


async def test_unknown_model_404_and_unconfigured_provider_503(client):
    r = await client.post("/v1/chat/completions", json={"model": "gpt-5-turbo", "messages": HELLO})
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = await client.post("/v1/chat/completions", json={"model": "local/llama3.2", "messages": HELLO})
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_not_configured"


async def test_validation_errors_are_400_in_openai_shape(client):
    r = await client.post("/v1/chat/completions", json={"model": "mock", "messages": []})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert "messages" in r.json()["error"]["message"]


async def test_request_id_is_echoed_when_valid_and_generated_otherwise(client):
    r = await client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert r.headers["x-request-id"] == "trace-123"
    r = await client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["x-request-id"] != "bad id with spaces"


async def test_models_and_health(client):
    models = (await client.get("/v1/models")).json()
    assert {m["id"] for m in models["data"]} >= {"fast", "smart", "local", "mock"}
    health = (await client.get("/health")).json()
    assert health["status"] == "ok" and "mock" in health["providers"]


async def test_client_disconnect_closes_the_provider_stream():
    """Simulates the ASGI server closing the SSE generator when the client goes away."""
    provider = RecordingProvider(words=["a", "b", "c", "d", "e"])
    request = ChatRequest(messages=HELLO, stream=True)
    opened = await open_stream(provider, request, "m")
    events = sse_events(
        opened=opened, request=request, completion_id="c", created=0, model="m",
        provider_name="openai", request_id="r", started=0.0,
    )
    await anext(events)  # role chunk
    await anext(events)  # first token
    await events.aclose()
    assert provider.stream_closed


# --- The real OpenAI SDK as a client: proves wire compatibility ---------------------------


@pytest.fixture
async def sdk(app):
    # openai>=3 ships its own HTTP stack (`httpx2`); older versions use `httpx`.
    try:
        import httpx2 as sdk_httpx
    except ImportError:  # pragma: no cover
        sdk_httpx = httpx
    http = sdk_httpx.AsyncClient(transport=sdk_httpx.ASGITransport(app=app), base_url="http://gateway/v1")
    async with openai.AsyncOpenAI(api_key="unused-in-phase-1", base_url="http://gateway/v1", http_client=http) as c:
        yield c


async def test_openai_sdk_non_streaming(sdk):
    resp = await sdk.chat.completions.create(model="mock", messages=HELLO)
    assert resp.choices[0].message.content == "Echo: hello gateway"
    assert resp.usage.total_tokens > 0


async def test_openai_sdk_streaming(sdk):
    stream = await sdk.chat.completions.create(
        model="mock", messages=HELLO, stream=True, stream_options={"include_usage": True}
    )
    parts, usage = [], None
    async for event in stream:
        if event.choices:
            parts.append(event.choices[0].delta.content or "")
        if event.usage:
            usage = event.usage
    assert "".join(parts) == "Echo: hello gateway"
    assert usage is not None and usage.completion_tokens > 0


async def test_openai_sdk_raises_typed_errors(sdk):
    with pytest.raises(openai.NotFoundError):
        await sdk.chat.completions.create(model="nope", messages=HELLO)
    with pytest.raises(openai.RateLimitError):
        await sdk.chat.completions.create(model="groq/llama", messages=HELLO)


async def test_openai_sdk_raises_on_mid_stream_error(sdk):
    stream = await sdk.chat.completions.create(model="mock/fail-midstream", messages=HELLO, stream=True)
    with pytest.raises(openai.APIError):
        async for _ in stream:
            pass


def test_sse_done_format():
    assert SSE_DONE == "data: [DONE]\n\n"
