"""Interchangeable forecasting adapters. Baselines need only numpy; model runtimes load lazily from local paths."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Quantiles:
    p10: np.ndarray
    p50: np.ndarray
    p90: np.ndarray
    basis: str
    corrections: list[str] = field(default_factory=list)


class Adapter(Protocol):
    name: str
    revision: str
    validated: bool
    min_history: int

    def predict(self, series: list[np.ndarray], horizon: int, units: list[str]) -> list[Quantiles]: ...


MIN_RESIDUALS = 20


def _band(values: np.ndarray, centre: np.ndarray, residuals_at, horizon: int, unit: str) -> Quantiles:
    """Horizon-specific empirical residual interval, or a visibly labelled fixed fallback for short input."""
    if len(values) - horizon >= MIN_RESIDUALS:
        lo, hi = np.empty(horizon), np.empty(horizon)
        for h in range(1, horizon + 1):
            q10, q90 = np.quantile(residuals_at(h), [0.1, 0.9])
            lo[h - 1], hi[h - 1] = min(q10, 0.0), max(q90, 0.0)
        # Uncertainty cannot shrink with distance; sampling noise in the residual quantiles can say otherwise.
        lo, hi = np.minimum.accumulate(lo), np.maximum.accumulate(hi)
        return Quantiles(centre + lo, centre, centre + hi, "historical-residuals")
    ahead = np.arange(1, horizon + 1)
    known = {"mCPU": 1.0, "MiB": 0.4}
    scale = known.get(unit) or max(abs(float(values[-1])), 1.0) / 400  # unknown units: proportional to the level
    return Quantiles(centre - scale * (90 + 20 * ahead), centre, centre + scale * (160 + 30 * ahead), "fixed-test-calibration")


class Baseline:
    """Runs a cheap per-series rule."""
    def one(self, values: np.ndarray, horizon: int, unit: str) -> Quantiles:
        raise NotImplementedError

    def predict(self, series: list[np.ndarray], horizon: int, units: list[str]) -> list[Quantiles]:
        return [self.one(v, horizon, u) for v, u in zip(series, units, strict=True)]


class LastValue(Baseline):
    name, revision, validated, min_history = "last-value", "persistence-1", False, 2

    def one(self, values: np.ndarray, horizon: int, unit: str) -> Quantiles:
        centre = np.full(horizon, values[-1], dtype=float)
        return _band(values, centre, lambda h: values[h:] - values[:-h], horizon, unit)


class RollingMedian(Baseline):
    name, revision, validated, min_history = "rolling-median", "rolling-median-1", False, 5
    window = 10

    def one(self, values: np.ndarray, horizon: int, unit: str) -> Quantiles:
        w = min(self.window, len(values))
        centre = np.full(horizon, float(np.median(values[-w:])))
        if len(values) - w + 1 - horizon < MIN_RESIDUALS:
            return _band(values[:1], centre, None, horizon, unit)
        # medians[i] summarises values up to index i+w-1, so the h-step target is i+w-1+h.
        medians = np.median(np.lib.stride_tricks.sliding_window_view(values, w), axis=1)
        return _band(values, centre, lambda h: values[w - 1 + h:] - medians[:len(values) - w + 1 - h], horizon, unit)


def ordered(rows: np.ndarray) -> Quantiles:
    """Model heads can cross by a rounding error. Sorting repairs that, and a repair is always reported."""
    fixed = np.sort(rows, axis=1)
    notes = ["quantiles-reordered"] if (fixed != rows).any() else []
    return Quantiles(fixed[:, 0], fixed[:, 1], fixed[:, 2], "model-quantiles", notes)


class Chronos2:
    """amazon/chronos-2 from a local directory. Never downloads; a missing path or library is reported as such."""
    name, validated, min_history = "chronos-2", False, 16

    def __init__(self) -> None:
        self.path = os.environ.get("CHRONOS2_PATH", "")
        self.revision = os.environ.get("CHRONOS2_REVISION", "unpinned")
        self._pipe = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            return self._ready()

    def _ready(self):
        if self._pipe is None:
            if not self.path or not os.path.isdir(self.path):
                raise ModelUnavailable("Chronos-2 weights are not installed (CHRONOS2_PATH)")
            if self.revision == "unpinned":
                raise ModelUnavailable("CHRONOS2_REVISION must pin the checkpoint digest")
            try:
                from chronos import Chronos2Pipeline  # type: ignore
            except ImportError as exc:
                raise ModelUnavailable("chronos-forecasting is not installed") from exc
            self._pipe = Chronos2Pipeline.from_pretrained(self.path, device_map=os.environ.get("MODEL_DEVICE", "cpu"))
        return self._pipe

    def predict(self, series: list[np.ndarray], horizon: int, units: list[str]) -> list[Quantiles]:
        found, _ = self._load().predict_quantiles([v.astype("float32") for v in series], prediction_length=horizon,
                                                  quantile_levels=[0.1, 0.5, 0.9])
        return [ordered(np.asarray(q, dtype=float).reshape(horizon, 3)) for q in found]


class TimesFM:
    """google-research/timesfm 2.5 with its quantile head. A build without that head is refused, not approximated."""
    name, validated, min_history = "timesfm", False, 32

    def __init__(self) -> None:
        self.path = os.environ.get("TIMESFM_PATH", "")
        self.revision = os.environ.get("TIMESFM_REVISION", "unpinned")
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            return self._ready()

    def _ready(self):
        if self._model is None:
            if not self.path or not os.path.isdir(self.path):
                raise ModelUnavailable("TimesFM weights are not installed (TIMESFM_PATH)")
            if self.revision == "unpinned":
                raise ModelUnavailable("TIMESFM_REVISION must pin the checkpoint digest")
            try:
                import timesfm  # type: ignore
            except ImportError as exc:
                raise ModelUnavailable("timesfm is not installed") from exc
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.path, torch_compile=False)
            model.compile(timesfm.ForecastConfig(max_context=int(os.environ.get("TIMESFM_MAX_CONTEXT", "1024")), max_horizon=128, normalize_inputs=True, per_core_batch_size=8,
                                                 use_continuous_quantile_head=True, fix_quantile_crossing=True))
            self._model = model
        return self._model

    def predict(self, series: list[np.ndarray], horizon: int, units: list[str]) -> list[Quantiles]:
        _, found = self._load().forecast(horizon=horizon, inputs=[v.astype("float32") for v in series])
        arr = np.asarray(found, dtype=float)
        if arr.ndim != 3 or arr.shape[2] < 10:
            raise ModelUnavailable("This TimesFM build returns no quantiles")
        return [ordered(row[:horizon][:, [1, 5, 9]]) for row in arr]  # column 0 is the mean, then p10 to p90


def registry() -> dict[str, Adapter]:
    return {a.name: a for a in (LastValue(), RollingMedian(), Chronos2(), TimesFM())}
