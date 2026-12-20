"""The OpenAI-compatible adapter, driven by a fake SDK client (no network)."""

from types import SimpleNamespace as NS

import groq
import httpx
import openai
import pytest

from app.providers.base import ProviderError
from app.providers.openai_compatible import OpenAICompatibleProvider, map_error
from app.schemas.request import ChatRequest

REQ = ChatRequest(messages=[{"role": "user", "content": "Say hello"}], temperature=0.1, max_tokens=20)
HTTP_REQ = httpx.Request("POST", "https://api.example.com/v1/chat/completions")


def status_error(cls, status):
    return cls("boom", response=httpx.Response(status, request=HTTP_REQ), body=None)


def chunk(content=None, finish=None, usage=None, **extra):
    choices = [] if content is None and finish is None else [NS(delta=NS(content=content), finish_reason=finish)]
    return NS(choices=choices, usage=usage, **extra)


class FakeStream:
    def __init__(self, chunks, fail_at=None):
        self.chunks, self.fail_at, self.closed = chunks, fail_at, False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for i, c in enumerate(self.chunks):
            if i == self.fail_at:
                raise status_error(openai.InternalServerError, 500)
            yield c

    async def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, []
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result

    async def close(self):
        pass


async def test_complete_forwards_params_and_maps_response():
    client = FakeClient(
        NS(
            choices=[NS(message=NS(content="Hello!"), finish_reason="stop")],
            usage=NS(prompt_tokens=9, completion_tokens=3),
            model="gpt-4o-mini-2024-07-18",
        )
    )
    provider = OpenAICompatibleProvider("openai", client)
    result = await provider.complete(REQ, "gpt-4o-mini")

    assert client.calls[0] == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Say hello"}],
        "temperature": 0.1,
        "max_tokens": 20,
    }
    assert result.text == "Hello!"
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.estimated) == (9, 3, False)


async def test_complete_estimates_usage_when_provider_omits_it():
    client = FakeClient(NS(choices=[NS(message=NS(content="x" * 40), finish_reason="stop")], usage=None, model=None))
    result = await OpenAICompatibleProvider("local", client).complete(REQ, "llama3.2")
    assert result.usage.estimated is True
    assert result.usage.completion_tokens == 10
    assert result.model == "llama3.2"


async def test_stream_yields_text_and_openai_style_usage():
    stream = FakeStream(
        [
            chunk(content=""),  # role-only chunk: skipped
            chunk(content="Hel"),
            chunk(content="lo"),
            chunk(finish="stop"),
            chunk(usage=NS(prompt_tokens=5, completion_tokens=2)),
        ]
    )
    client = FakeClient(stream)
    provider = OpenAICompatibleProvider("openai", client)
    out = [c async for c in provider.stream(REQ, "gpt-4o-mini")]

    assert client.calls[0]["stream"] is True
    assert client.calls[0]["stream_options"] == {"include_usage": True}
    assert "".join(c.delta for c in out) == "Hello"
    assert out[0].delta == "Hel"  # first yielded chunk is the first real token
    assert out[-1].usage.prompt_tokens == 5 and not out[-1].usage.estimated
    assert stream.closed


async def test_stream_reads_groq_x_groq_usage_and_skips_stream_options():
    stream = FakeStream(
        [chunk(content="Hi"), chunk(finish="stop", x_groq=NS(usage=NS(prompt_tokens=4, completion_tokens=1)))]
    )
    client = FakeClient(stream)
    out = [c async for c in OpenAICompatibleProvider("groq", client, request_stream_usage=False).stream(REQ, "m")]
    assert "stream_options" not in client.calls[0]
    assert out[-1].usage.completion_tokens == 1


async def test_stream_estimates_usage_when_never_reported():
    out = [c async for c in OpenAICompatibleProvider("local", FakeClient(FakeStream([chunk(content="abcdefgh")]))).stream(REQ, "m")]
    assert out[-1].usage.estimated and out[-1].usage.completion_tokens == 2


async def test_error_before_stream_starts_is_normalized():
    client = FakeClient(error=status_error(openai.RateLimitError, 429))
    gen = OpenAICompatibleProvider("openai", client).stream(REQ, "m")
    with pytest.raises(ProviderError) as exc:
        await anext(gen)
    assert exc.value.kind == "rate_limited" and exc.value.status_code == 429 and exc.value.retryable


async def test_error_mid_stream_is_normalized_and_upstream_closed():
    stream = FakeStream([chunk(content="a"), chunk(content="b")], fail_at=1)
    gen = OpenAICompatibleProvider("openai", FakeClient(stream)).stream(REQ, "m")
    assert (await anext(gen)).delta == "a"
    with pytest.raises(ProviderError) as exc:
        await anext(gen)
    assert exc.value.kind == "upstream_error"
    assert stream.closed


async def test_closing_the_generator_closes_the_upstream_stream():
    stream = FakeStream([chunk(content="a"), chunk(content="b"), chunk(content="c")])
    gen = OpenAICompatibleProvider("openai", FakeClient(stream)).stream(REQ, "m")
    await anext(gen)
    await gen.aclose()  # what happens when the HTTP client disconnects
    assert stream.closed


@pytest.mark.parametrize(
    ("exc", "kind", "retryable"),
    [
        (openai.APITimeoutError(request=HTTP_REQ), "timeout", True),
        (groq.APITimeoutError(request=HTTP_REQ), "timeout", True),
        (openai.APIConnectionError(request=HTTP_REQ), "connection", True),
        (status_error(openai.RateLimitError, 429), "rate_limited", True),
        (status_error(groq.RateLimitError, 429), "rate_limited", True),
        (status_error(openai.InternalServerError, 503), "upstream_error", True),
        (status_error(openai.AuthenticationError, 401), "auth", False),
        (status_error(openai.BadRequestError, 400), "bad_request", False),
        (status_error(openai.NotFoundError, 404), "not_found", False),
        (httpx.ReadTimeout("slow", request=HTTP_REQ), "timeout", True),
        (RuntimeError("weird"), "upstream_error", True),
    ],
)
def test_map_error(exc, kind, retryable):
    err = map_error("p", exc)
    assert (err.kind, err.retryable, err.provider) == (kind, retryable, "p")
