"""Common HTTP behaviour: error envelope, trace ids, health, metrics, bounded concurrency."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("forecast-service")
MAX_BODY = 2 * 1024 * 1024


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.status, self.code, self.message, self.retryable = status, code, message, retryable


def error_response(request: Request, status: int, code: str, message: str, retryable: bool = False) -> JSONResponse:
    trace = getattr(request.state, "trace_id", "unknown")
    return JSONResponse({"code": code, "message": message, "retryable": retryable, "trace_id": trace}, status)


def create_app(name: str, version: str, ready: Callable[[], dict] | None = None, max_inflight: int = 0) -> FastAPI:
    app = FastAPI(title=name, version=version)
    registry = CollectorRegistry()
    requests = Counter("service_http_requests", "Requests", ["service", "route", "status"], registry=registry)
    latency = Histogram("service_http_seconds", "Request duration", ["service", "route"], registry=registry)
    app.state.registry = registry
    slots = threading.BoundedSemaphore(max_inflight) if max_inflight else None

    @app.middleware("http")
    async def wrap(request: Request, call_next):
        given = request.headers.get("x-trace-id", "")
        request.state.trace_id = given if 0 < len(given) <= 64 and given.replace("-", "").isalnum() else uuid.uuid4().hex
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > MAX_BODY):
            return error_response(request, 413, "BODY_TOO_LARGE", "Request body exceeds 2 MiB")
        limited = slots is not None and request.method == "POST"
        if limited and not slots.acquire(blocking=False):  # type: ignore[union-attr]
            return error_response(request, 429, "BUSY", "Concurrency limit reached", True)
        t0 = time.monotonic()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error trace=%s", request.state.trace_id)
            response = error_response(request, 500, "INTERNAL", "Internal error", True)
        finally:
            if limited:
                slots.release()  # type: ignore[union-attr]
        route = getattr(request.scope.get("route"), "path", "unmatched")
        requests.labels(name, route, response.status_code).inc()
        latency.labels(name, route).observe(time.monotonic() - t0)
        response.headers["x-trace-id"] = request.state.trace_id
        return response

    @app.exception_handler(ApiError)
    async def on_api(request: Request, exc: ApiError):
        return error_response(request, exc.status, exc.code, exc.message, exc.retryable)

    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return error_response(request, 422, "INVALID_INPUT", f"{where}: {first.get('msg')}".strip(": "))

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException):
        return error_response(request, exc.status_code, f"HTTP_{exc.status_code}", str(exc.detail))

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    def readyz() -> dict:
        return {"status": "ready", **(ready() if ready else {})}

    @app.get("/version", tags=["ops"])
    def version_() -> dict:
        return {"service": name, "version": version, "contract": "1.0"}

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")

    return app
