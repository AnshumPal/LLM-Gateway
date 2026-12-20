"""GET /v1/models: the model aliases clients can use, and whether each is available."""

from fastapi import APIRouter, Request

from app.services.routing import ModelResolver

router = APIRouter(tags=["models"])


@router.get("/v1/models")
async def list_models(request: Request) -> dict:
    resolver: ModelResolver = request.app.state.resolver
    return {"object": "list", "data": resolver.list_models()}
