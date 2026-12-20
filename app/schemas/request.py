"""Request models for the OpenAI-compatible API.

Only the request side is modelled with Pydantic: it is what we must validate. Responses are
built as plain dicts in `app/schemas/response.py` so their shape matches OpenAI's wire format exactly.
"""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    # extra="allow" passes through fields like `name` or `tool_call_id` untouched.
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    # A plain string, or OpenAI's list-of-parts form: [{"type": "text", "text": "..."}]
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        """The message's text, whichever content form it uses."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        return "".join(
            part.get("text", "") for part in self.content if part.get("type") == "text"
        )


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    # Unknown OpenAI parameters are ignored rather than rejected, so clients written for
    # OpenAI keep working. Only the fields below are forwarded to providers.
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    user: str | None = None

    FORWARDED_PARAMS: ClassVar[tuple[str, ...]] = (
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "user",
    )

    def sampling_params(self) -> dict[str, Any]:
        """Generation parameters the client actually set, ready to forward upstream."""
        return {
            name: getattr(self, name)
            for name in self.FORWARDED_PARAMS
            if getattr(self, name) is not None
        }

    def prompt_text(self) -> str:
        return "\n".join(message.text() for message in self.messages)

    @property
    def wants_stream_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.include_usage)
