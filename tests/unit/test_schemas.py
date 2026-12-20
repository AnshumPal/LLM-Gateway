import pytest
from pydantic import ValidationError

from app.schemas.request import ChatRequest


def test_sampling_params_only_includes_fields_the_client_set():
    req = ChatRequest(messages=[{"role": "user", "content": "hi"}], temperature=0.2, max_tokens=50)
    assert req.sampling_params() == {"temperature": 0.2, "max_tokens": 50}


def test_unknown_openai_params_are_ignored_not_rejected():
    req = ChatRequest.model_validate(
        {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 2}, "n": 1}
    )
    assert "logit_bias" not in req.sampling_params()


def test_message_text_handles_content_parts():
    req = ChatRequest.model_validate(
        {
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "there"}]},
            ]
        }
    )
    assert req.messages[1].text() == "hello there"
    assert req.prompt_text() == "be brief\nhello there"


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": []},
        {"messages": [{"role": "robot", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": 3},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
    ],
)
def test_invalid_requests_are_rejected(payload):
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(payload)


def test_wants_stream_usage():
    base = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    assert not ChatRequest.model_validate(base).wants_stream_usage
    assert ChatRequest.model_validate({**base, "stream_options": {"include_usage": True}}).wants_stream_usage
