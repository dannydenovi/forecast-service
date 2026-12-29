"""Wire contracts. Versioned with the service; every timestamp is timezone-aware UTC."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, model_validator

from .timeutil import iso, parse

QUANTILES = [0.1, 0.5, 0.9]

UTCTime = Annotated[datetime, AfterValidator(parse), PlainSerializer(iso, return_type=str)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Unit = Annotated[str, Field(min_length=1, max_length=16)]
Id = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:\-]+$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ErrorBody(Contract):
    code: str
    message: str
    retryable: bool = False
    trace_id: str


class SeriesIn(Contract):
    id: Id
    unit: Unit
    start: UTCTime
    values: list[Finite] = Field(min_length=1, max_length=4096)
    # Physical range of the quantity. Forecasts are clipped to it and the correction is reported.
    minimum: Finite | None = 0
    maximum: Finite | None = None

    @model_validator(mode="after")
    def _physical(self) -> SeriesIn:
        if self.minimum is not None and min(self.values) < self.minimum:
            raise ValueError("a value is below the declared minimum")
        if self.maximum is not None and max(self.values) > self.maximum:
            raise ValueError("a value is above the declared maximum")
        return self


class ForecastRequest(Contract):
    request_id: Id
    adapter: str = Field("last-value", min_length=1, max_length=64)
    step_s: int = Field(30, ge=5, le=3600)
    horizon_s: int = Field(600, ge=5, le=86400)
    quantiles: list[float] = Field(default_factory=lambda: list(QUANTILES))
    series: list[SeriesIn] = Field(min_length=1, max_length=64)
    calibration_windows: int = Field(0, ge=0, le=8)  # 0 returns the model range as it is

    @model_validator(mode="after")
    def _shape(self) -> ForecastRequest:
        if self.horizon_s % self.step_s:
            raise ValueError("horizon_s must be divisible by step_s")
        if self.horizon_s // self.step_s > 120:
            raise ValueError("at most 120 forecast steps")
        if self.quantiles != QUANTILES:
            raise ValueError("quantiles must be [0.1, 0.5, 0.9]")
        if len({s.id for s in self.series}) != len(self.series):
            raise ValueError("series ids must be unique")
        if len({self.cutoff_of(s) for s in self.series}) != 1:
            raise ValueError("all series must share one cutoff")
        return self

    def cutoff_of(self, s: SeriesIn) -> datetime:
        return s.start + timedelta(seconds=self.step_s * (len(s.values) - 1))

    @property
    def horizon(self) -> int:
        return self.horizon_s // self.step_s

    @property
    def cutoff(self) -> datetime:
        return self.cutoff_of(self.series[0])


class SeriesOut(Contract):
    id: Id
    unit: Unit
    first_target: UTCTime
    p10: list[Finite]
    p50: list[Finite]
    p90: list[Finite]

    @model_validator(mode="after")
    def _ordered(self) -> SeriesOut:
        if not len(self.p10) == len(self.p50) == len(self.p90):
            raise ValueError("quantile lengths differ")
        if any(not (a <= b <= c) for a, b, c in zip(self.p10, self.p50, self.p90, strict=True)):
            raise ValueError("quantiles are crossed")
        return self


class ForecastResponse(Contract):
    forecast_id: Id
    model: str
    model_revision: str
    cutoff: UTCTime
    issued_at: UTCTime
    step_s: int
    series: list[SeriesOut]
    # Optional provenance; absent in the minimal wire fixture.
    interval_basis: str | None = None
    validated: bool = False
    duration_ms: float | None = None
    corrections: list[str] = Field(default_factory=list)


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()
