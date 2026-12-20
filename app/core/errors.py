"""Error handling: every error leaves the gateway in OpenAI's error shape.

    {"error": {"message": "...", "type": "...", "code": "...", "param": null}}

so OpenAI SDKs raise their usual typed exceptions (RateLimitError, NotFoundError, ...).
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.providers.base import ProviderError

logger = logging.getLogger(__name__)


class GatewayError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.type = type
        self.code = code


def error_body(message: str, type: str, code: str | None = None, **extra: object) -> dict:
    return {"error": {"message": message, "type": type, "code": code, "param": None, **extra}}


# How a provider failure is reported to the client. The client did nothing wrong when a
# provider is down or our key is bad, so those become 5xx; only a request the provider
# rejected as invalid becomes 400.
_PROVIDER_STATUS = {
    "timeout": (504, "provider_timeout"),
    "connection": (502, "provider_unreachable"),
    "rate_limited": (429, "provider_rate_limited"),
    "auth": (502, "provider_auth_failed"),
    "bad_request": (400, "provider_rejected_request"),
    "not_found": (404, "model_not_found"),
    "upstream_error": (502, "provider_error"),
}


def provider_error_status(exc: ProviderError) -> tuple[int, str]:
    return _PROVIDER_STATUS.get(exc.kind, (502, "provider_error"))


def provider_error_body(exc: ProviderError) -> dict:
    _, code = provider_error_status(exc)
    error_type = "invalid_request_error" if exc.kind in {"bad_request", "not_found"} else "server_error"
    return error_body(
        f"{exc.provider}: {exc.message}",
        error_type,
        code,
        provider=exc.provider,
        upstream_status=exc.status_code,
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(error_body(exc.message, exc.type, exc.code), status_code=exc.status_code)

    @app.exception_handler(ProviderError)
    async def _provider_error(request: Request, exc: ProviderError) -> JSONResponse:
        status, _ = provider_error_status(exc)
        logger.warning(
            "provider error request_id=%s provider=%s kind=%s upstream_status=%s msg=%s",
            getattr(request.state, "request_id", "-"),
            exc.provider,
            exc.kind,
            exc.status_code,
            exc.message,
        )
        return JSONResponse(provider_error_body(exc), status_code=status)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # OpenAI answers malformed requests with 400, not FastAPI's default 422.
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = f"{location}: {first.get('msg', 'invalid request')}" if location else "invalid request"
        return JSONResponse(error_body(message, "invalid_request_error", "invalid_request"), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            error_body(str(exc.detail), "invalid_request_error"),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )
