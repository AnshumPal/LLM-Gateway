"""Turns the `model` a client sends into a concrete (provider, model) target.

Accepted forms:
    "fast"                         an alias from settings.route_aliases
    "groq/llama-3.1-8b-instant"    explicit provider/model
    "local/llama3.2:3b"            model names may contain ":" (Ollama tags) ...
    "groq/meta-llama/llama-4-x"    ... and "/" (only the first "/" splits)
    (omitted)                      settings.default_model

Phase 2 changes `resolve()` to return an ordered list of targets (a fallback chain).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from app.core.errors import GatewayError
from app.providers.base import LLMProvider
from app.providers.registry import KNOWN_PROVIDERS


@dataclass(frozen=True, slots=True)
class Target:
    provider: str
    model: str

    @classmethod
    def parse(cls, spec: str) -> Target | None:
        provider, sep, model = spec.partition("/")
        if not sep or not provider or not model:
            return None
        return cls(provider=provider, model=model)

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class ModelResolver:
    def __init__(
        self,
        providers: Mapping[str, LLMProvider],
        aliases: Mapping[str, str],
        default_model: str,
    ) -> None:
        self._providers = providers
        self._aliases = dict(aliases)
        self._default = default_model

    def resolve(self, model: str | None) -> tuple[Target, LLMProvider]:
        requested = (model or self._default).strip()
        spec = self._aliases.get(requested, requested)
        target = Target.parse(spec)

        if target is None or target.provider not in KNOWN_PROVIDERS:
            raise GatewayError(
                404,
                f"The model '{requested}' does not exist. Use an alias "
                f"({', '.join(sorted(self._aliases))}) or 'provider/model' with provider in "
                f"{sorted(KNOWN_PROVIDERS)}.",
                type="invalid_request_error",
                code="model_not_found",
            )
        provider = self._providers.get(target.provider)
        if provider is None:
            raise GatewayError(
                503,
                f"Provider '{target.provider}' is not configured on this gateway "
                f"(missing API key or disabled).",
                type="server_error",
                code="provider_not_configured",
            )
        return target, provider

    def list_models(self) -> list[dict[str, object]]:
        """Aliases plus a note of whether each one is currently usable."""
        models = []
        for alias, spec in sorted(self._aliases.items()):
            target = Target.parse(spec)
            models.append(
                {
                    "id": alias,
                    "object": "model",
                    "owned_by": "llm-gateway",
                    "target": spec,
                    "available": bool(target and target.provider in self._providers),
                }
            )
        return models

    @property
    def configured_providers(self) -> list[str]:
        return sorted(self._providers)
