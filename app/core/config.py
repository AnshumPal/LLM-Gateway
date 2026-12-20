"""Runtime configuration, read from environment variables (and an optional .env file)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Friendly names clients can send as `model`. Each maps to exactly one "provider/model" in
# Phase 1. Phase 2 turns the value into an ordered fallback chain.
DEFAULT_ALIASES: dict[str, str] = {
    "fast": "groq/llama-3.1-8b-instant",
    "smart": "openai/gpt-4o-mini",
    "local": "local/llama3.2",
    "mock": "mock/echo-1",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "llm-gateway"
    log_level: str = "INFO"

    # OpenAI
    openai_api_key: str | None = None
    openai_base_url: str | None = None

    # Groq
    groq_api_key: str | None = None

    # Local model served through an OpenAI-compatible API (Ollama by default)
    local_enabled: bool = True
    local_base_url: str = "http://localhost:11434/v1"
    local_api_key: str = "ollama"  # Ollama ignores it, but the SDK requires a value

    # Mock provider: deterministic, offline, used by tests and demos
    mock_enabled: bool = True
    mock_latency_ms: int = 50

    # Routing
    route_aliases: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_ALIASES))
    default_model: str = "fast"

    # Timeouts. `request_timeout_s` is httpx's read timeout: the longest silence allowed
    # between bytes from the provider, so it also bounds time-to-first-token.
    request_timeout_s: float = 60.0
    connect_timeout_s: float = 5.0
    # SDK-level retries are off on purpose: Phase 2 owns retries centrally (see README).
    provider_max_retries: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
