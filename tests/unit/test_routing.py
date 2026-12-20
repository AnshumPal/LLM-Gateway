import pytest

from app.core.errors import GatewayError
from app.providers.mock import MockProvider
from app.services.routing import ModelResolver, Target

ALIASES = {"fast": "groq/llama-3.1-8b-instant", "mock": "mock/echo-1", "broken": "nonsense"}


@pytest.fixture
def resolver():
    return ModelResolver({"mock": MockProvider(), "groq": MockProvider("groq")}, ALIASES, default_model="mock")


def test_alias_resolves_to_its_target(resolver):
    target, provider = resolver.resolve("fast")
    assert target == Target("groq", "llama-3.1-8b-instant")
    assert provider.name == "groq"


def test_explicit_provider_model(resolver):
    target, _ = resolver.resolve("mock/anything")
    assert target == Target("mock", "anything")


def test_missing_model_uses_default(resolver):
    target, _ = resolver.resolve(None)
    assert target == Target("mock", "echo-1")


def test_only_first_slash_splits_and_colons_survive(resolver):
    assert resolver.resolve("groq/meta-llama/llama-4-scout")[0].model == "meta-llama/llama-4-scout"
    assert Target.parse("local/llama3.2:3b") == Target("local", "llama3.2:3b")


@pytest.mark.parametrize("model", ["gpt-4o", "unknown/model", "broken", "/x", "mock/"])
def test_unknown_models_are_404(resolver, model):
    with pytest.raises(GatewayError) as exc:
        resolver.resolve(model)
    assert exc.value.status_code == 404
    assert exc.value.code == "model_not_found"


def test_known_but_unconfigured_provider_is_503(resolver):
    with pytest.raises(GatewayError) as exc:
        resolver.resolve("openai/gpt-4o-mini")
    assert exc.value.status_code == 503
    assert exc.value.code == "provider_not_configured"


def test_list_models_reports_availability(resolver):
    models = {m["id"]: m for m in resolver.list_models()}
    assert models["fast"]["available"] is True
    assert models["broken"]["available"] is False
