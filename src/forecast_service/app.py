from __future__ import annotations

import os

from .contracts import ErrorBody, ForecastRequest, ForecastResponse
from .core import Forecaster
from .service import create_app

ERRORS: dict = {c: {"model": ErrorBody} for c in (409, 422, 429, 503)}


def build(forecaster: Forecaster | None = None):
    core = forecaster or Forecaster(archive=os.environ.get("FORECAST_ARCHIVE") or None)
    app = create_app("forecast-service", "1.1.0", max_inflight=int(os.environ.get("MAX_INFLIGHT", "4")),
                     ready=lambda: {"models": core.models()})

    @app.post("/v1/forecast", response_model=ForecastResponse, responses=ERRORS)
    def forecast(req: ForecastRequest) -> ForecastResponse:
        return core.forecast(req)

    @app.get("/v1/models")
    def models() -> list[dict]:
        return core.models()

    return app


app = build()
