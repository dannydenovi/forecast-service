"""Widen a model's p10 to p90 range using the errors the same model makes on earlier parts of the same history.

Split-conformal in spirit: forecasts are issued from several earlier cutoffs, scored against readings that followed, and the range
grows by the 80th percentile of the misses. The median is never touched and a range never shrinks.
"""
from __future__ import annotations

import itertools

import numpy as np

from .adapters import Adapter, Quantiles

BUCKETS = 6        # errors are pooled within sixths of the horizon, so a few windows give enough samples
MIN_WINDOW = 32


def cutoffs(length: int, horizon: int, windows: int, minimum: int) -> list[int]:
    """Earlier history lengths, evenly spaced, each followed by a full horizon of known readings."""
    last, first = length - horizon, max(minimum, MIN_WINDOW, (length - horizon) // 2)
    if last < first:
        return []
    return sorted({round(x) for x in np.linspace(first, last, windows)})


def predict(adapter: Adapter, history: list[np.ndarray], horizon: int, units: list[str], windows: int) -> list[Quantiles]:
    cuts = [cutoffs(len(v), horizon, windows, adapter.min_history) for v in history]
    batch = [*history, *(v[:c] for v, cs in zip(history, cuts, strict=True) for c in cs)]
    names = [*units, *(u for u, cs in zip(units, cuts, strict=True) for _ in cs)]
    found = adapter.predict(batch, horizon, names)
    out, at = [], len(history)
    edges = np.linspace(0, horizon, min(BUCKETS, horizon) + 1).round().astype(int)
    for v, q, cs in zip(history, found, cuts, strict=False):
        past, at = found[at:at + len(cs)], at + len(cs)
        if not cs:
            out.append(Quantiles(q.p10, q.p50, q.p90, q.basis, [*q.corrections, "calibration-skipped-short-history"]))
            continue
        miss = np.array([np.maximum(p.p10 - v[c:c + horizon], v[c:c + horizon] - p.p90) for p, c in zip(past, cs, strict=True)])
        grow = np.empty(horizon)
        for a, b in itertools.pairwise(edges):
            grow[a:b] = max(0.0, float(np.quantile(miss[:, a:b], 0.8)))
        grow = np.maximum.accumulate(grow)  # uncertainty does not shrink with distance
        out.append(Quantiles(q.p10 - grow, q.p50, q.p90 + grow, q.basis + "+calibrated", q.corrections))
    return out
