import math
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from forecast_service.adapters import Baseline, Quantiles, ordered
from forecast_service.app import build
from forecast_service.contracts import ForecastRequest
from forecast_service.core import Forecaster

START = "2026-01-15T08:00:00Z"


def body(*series, **kw):
    return {"request_id": "r", "adapter": "rolling-median", "step_s": 15, "horizon_s": 600,
            "series": [{"id": f"s{i}", "unit": "%", "start": START, "values": v} for i, v in enumerate(series)], **kw}


def post(b, f=None):
    return TestClient(build(f or Forecaster())).post("/v1/forecast", json=b)


@pytest.mark.parametrize("adapter", ["last-value", "rolling-median"])
def test_many_series_get_ordered_bands(adapter):
    wave = [30 + 5 * math.sin(i / 5) for i in range(240)]
    r = post(body(*[wave] * 6, adapter=adapter)).json()
    assert len(r["series"]) == 6 and r["interval_basis"] == "historical-residuals"
    for s in r["series"]:
        assert len(s["p50"]) == 40
        assert all(a <= b <= c for a, b, c in zip(s["p10"], s["p50"], s["p90"], strict=True))


def test_declared_range_is_enforced_and_reported():
    b = body([90 + (i % 11) for i in range(200)][:200])
    b["series"][0]["values"] = [min(v, 100) for v in b["series"][0]["values"]]
    b["series"][0]["maximum"] = 95
    assert post(b).status_code == 422
    b["series"][0]["maximum"] = 100
    assert max(post(b).json()["series"][0]["p90"]) <= 100


@pytest.mark.parametrize(("change", "status", "code"), [
    ({"adapter": "nope"}, 422, "UNKNOWN_ADAPTER"), ({"horizon_s": 601}, 422, "INVALID_INPUT"),
    ({"quantiles": [0.5]}, 422, "INVALID_INPUT"), ({"adapter": "chronos-2"}, 503, "MODEL_UNAVAILABLE"),
    ({"adapter": "timesfm"}, 503, "MODEL_UNAVAILABLE")])
def test_errors_are_explicit(change, status, code):
    r = post(body([1.0] * 64, **change))
    assert (r.status_code, r.json()["code"]) == (status, code)


def test_reused_request_id_with_other_input_is_refused():
    f = Forecaster()
    assert post(body([1.0] * 64), f).status_code == 200
    assert post(body([1.0] * 64), f).status_code == 200
    assert post(body([2.0] * 64), f).json()["code"] == "REQUEST_ID_REUSED"


def test_invalid_model_output_is_refused_and_rounding_is_repaired():
    class Broken(Baseline):
        name, revision, validated, min_history = "x", "1", False, 1

        def one(self, v, h, unit):
            return Quantiles(np.full(h, 9.0), np.full(h, np.nan), np.full(h, 9.0), "x")
    assert post(body([1.0] * 9, adapter="x"), Forecaster({"x": Broken()})).json()["code"] == "MODEL_OUTPUT_INVALID"
    fixed = ordered(np.array([[1.0, 0.9999999, 2.0]]))
    assert fixed.p10[0] <= fixed.p50[0] and fixed.corrections == ["quantiles-reordered"]


def test_starts_without_model_libraries():
    code = "import sys, forecast_service.app; assert not {'torch', 'chronos', 'timesfm'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": "src", "PATH": "/usr/bin"})


class Overconfident:
    """Right on average, with a range far too narrow for the noise."""
    name, revision, validated, min_history = "narrow", "r1", False, 2

    def predict(self, series, horizon, units):
        self.batch = len(series)
        c = [np.full(horizon, 50.0) for _ in series]
        return [Quantiles(x - 0.1, x, x + 0.1, "test") for x in c]


def test_calibration_widens_a_range_that_is_too_narrow():
    rng = np.random.default_rng(3)
    values = (50 + rng.normal(0, 5, 360)).clip(0).tolist()
    model = Overconfident()
    core = Forecaster({"narrow": model})

    def ask(w):
        return core.forecast(ForecastRequest.model_validate(
            body(values, request_id=f"c{w}", adapter="narrow", step_s=10, calibration_windows=w)))
    raw, cal = ask(0), ask(5)
    assert model.batch == 6 and cal.model_revision == "r1+cal5" and cal.interval_basis == "test+calibrated"
    assert cal.series[0].p50 == raw.series[0].p50
    future = 50 + rng.normal(0, 5, (400, 60))
    s = cal.series[0]
    inside = ((future >= np.array(s.p10)) & (future <= np.array(s.p90))).mean()
    assert 0.7 <= inside <= 0.93, inside


def test_calibration_uses_only_the_history_it_was_given():
    from forecast_service.calibration import cutoffs
    assert all(c + 60 <= 360 for c in cutoffs(360, 60, 5, 16)) and cutoffs(80, 60, 5, 16) == []
