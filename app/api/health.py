"""GET /health: liveness check and which providers are configured."""

from fastapi import APIRouter, Request

from app import __version__
from app.services.routing import ModelResolver

router = APIRouter(tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict:
    resolver: ModelResolver = request.app.state.resolver
    return {"status": "ok", "version": __version__, "providers": resolver.configured_providers}
