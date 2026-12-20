"""Application factory.

`create_app()` takes optional settings and providers so tests can inject fakes; production
uses the module-level `app` (run with `uvicorn app.main:app`).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api import chat, health, models
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.middleware import RequestIDMiddleware
from app.providers.base import LLMProvider
from app.providers.registry import build_providers
from app.services.routing import ModelResolver


def create_app(
    settings: Settings | None = None,
    providers: Mapping[str, LLMProvider] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    provider_map = dict(providers) if providers is not None else build_providers(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.gather(*(p.aclose() for p in provider_map.values()))

    app = FastAPI(
        title="LLM Gateway",
        version=__version__,
        description="One OpenAI-compatible API in front of OpenAI, Groq and a local model.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.providers = provider_map
    app.state.resolver = ModelResolver(provider_map, settings.route_aliases, settings.default_model)

    app.add_middleware(RequestIDMiddleware)
    register_error_handlers(app)
    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(health.router)
    return app


app = create_app()
