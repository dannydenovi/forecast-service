"""Pure forecasting core: validated request in, validated and immutable issuance out."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta

import numpy as np

from . import calibration
from .adapters import Adapter, ModelUnavailable, registry
from .contracts import ForecastRequest, ForecastResponse, SeriesOut, digest
from .service import ApiError
from .timeutil import utcnow

PREPROCESSING = "identity-1"


class Forecaster:
    def __init__(self, adapters: dict[str, Adapter] | None = None, archive: str | None = None, keep: int = 4096):
        self.adapters = adapters or registry()
        self.archive = archive
        # Promotion is an operator decision backed by a recorded benchmark: "adapter@revision,..."
        self.accepted = {v.strip() for v in os.environ.get("VALIDATED_MODELS", "").split(",") if v.strip()}
        self.keep = keep
        self._issued: OrderedDict[str, tuple[str, ForecastResponse]] = OrderedDict()
        self._lock = threading.Lock()

    def forecast(self, req: ForecastRequest, now: datetime | None = None) -> ForecastResponse:
        now = now or utcnow()
        fingerprint = digest(req.model_dump(mode="json"))
        with self._lock:
            known = self._issued.get(req.request_id)
        if known:
            if known[0] != fingerprint:
                raise ApiError(409, "REQUEST_ID_REUSED", "request_id was already used with different input")
            return known[1]
        if req.cutoff > now:
            raise ApiError(422, "FUTURE_INPUT", "Input contains timestamps after the current time")
        adapter = self.adapters.get(req.adapter)
        if adapter is None:
            raise ApiError(422, "UNKNOWN_ADAPTER", f"Available adapters: {', '.join(sorted(self.adapters))}")
        t0 = time.perf_counter()
        out: list[SeriesOut] = []
        bases: set[str] = set()
        corrections: list[str] = []
        history = [np.asarray(s.values, dtype=float) for s in req.series]
        if min(map(len, history)) < adapter.min_history:
            raise ApiError(422, "HISTORY_TOO_SHORT", f"{adapter.name} needs at least {adapter.min_history} values")
        try:
            units, w = [s.unit for s in req.series], req.calibration_windows
            results = calibration.predict(adapter, history, req.horizon, units, w) if w else adapter.predict(history, req.horizon, units)
        except ModelUnavailable as exc:
            raise ApiError(503, "MODEL_UNAVAILABLE", str(exc), False) from exc
        for s, q in zip(req.series, results, strict=True):
            stack = np.vstack([q.p10, q.p50, q.p90])
            if stack.shape != (3, req.horizon) or not np.isfinite(stack).all():
                raise ApiError(503, "MODEL_OUTPUT_INVALID", "Model returned missing or non-finite quantiles", True)
            if (np.diff(stack, axis=0) < 0).any():
                raise ApiError(503, "MODEL_OUTPUT_INVALID", "Model returned crossed quantiles", True)
            clipped = np.clip(stack, s.minimum, s.maximum) if (s.minimum, s.maximum) != (None, None) else stack
            if (clipped != stack).any():
                corrections.append(f"{s.id}:clipped-to-range")
            corrections += q.corrections
            bases.add(q.basis)
            out.append(SeriesOut(id=s.id, unit=s.unit, first_target=req.cutoff + timedelta(seconds=req.step_s),
                                 p10=clipped[0].tolist(), p50=clipped[1].tolist(), p90=clipped[2].tolist()))
        revision = adapter.revision + (f"+cal{w}" if w else "")  # a calibrated model is accepted separately
        ms = round((time.perf_counter() - t0) * 1000, 3)
        fid = "f-" + digest([req.request_id, fingerprint, revision])[7:23]
        res = ForecastResponse(forecast_id=fid, model=adapter.name, model_revision=revision,
                               cutoff=req.cutoff, issued_at=now, step_s=req.step_s, series=out,
                               interval_basis="+".join(sorted(bases)), validated=self._validated(adapter, revision),
                               duration_ms=ms, corrections=corrections)
        with self._lock:
            raced = self._issued.setdefault(req.request_id, (fingerprint, res))
            if raced[1] is not res:
                return raced[1]
            while len(self._issued) > self.keep:
                self._issued.popitem(last=False)
            if self.archive:
                record = {"input_digest": fingerprint, "preprocessing": PREPROCESSING,
                          "input": req.model_dump(mode="json"), "output": res.model_dump(mode="json")}
                fd = os.open(self.archive, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a") as fh:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        return res

    def _validated(self, a: Adapter, revision: str | None = None) -> bool:
        return a.validated or f"{a.name}@{revision or a.revision}" in self.accepted

    def models(self) -> list[dict]:
        rows = []
        for a in self.adapters.values():
            path = getattr(a, "path", None)
            ok = path is None or (bool(path) and os.path.isdir(path))
            rows.append({"adapter": a.name, "revision": a.revision, "validated": self._validated(a),
                         "min_history": a.min_history, "available": ok,
                         "reason": None if ok else "Local weights not installed"})
        return rows
