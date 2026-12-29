# forecast-service

Send recent values of any time series and get a forecast with a likely range (p10, p50, p90). The service knows nothing about Kubernetes or where the data comes from.

| Adapter | What it is |
|---|---|
| `chronos-2` | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) |
| `timesfm` | [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch) |
| `rolling-median`, `last-value` | Fast baselines without model weights |

## Run

```
uv sync --extra models
uv run python -m forecast_service.fetch ./models chronos-2@<commit>
CHRONOS2_PATH=./models/chronos-2 CHRONOS2_REVISION=<commit> uv run uvicorn --factory forecast_service.app:build --port 8080
```

Or build the image with `docker build -t forecast-service .`. Leave out `--extra models` if you only need the baselines.

## Use

```
curl localhost:8080/v1/forecast -H 'content-type: application/json' -d '{
  "request_id": "demo-1", "adapter": "chronos-2", "step_s": 15, "horizon_s": 600,
  "series": [{"id": "node-1.cpu", "unit": "%", "start": "2026-01-15T10:00:00Z", "values": [21, 22, 20], "maximum": 100}]}'
```

Values are evenly spaced by `step_s`, oldest first. One request takes up to 64 series and 120 future steps. Each adapter needs a minimum history: 16 values for Chronos-2, 32 for TimesFM. The full contract is in [openapi.json](openapi.json).

### Calibrated ranges

Model ranges can be too narrow on data the model has not seen. With `"calibration_windows": 5` the service also forecasts from five
earlier points of the history you send, measures the misses, and widens p10 and p90 by them. The median does not change, a range never
shrinks, `model_revision` gains `+cal5`, and the cost is about six times one forecast.

## Settings

| Variable | Meaning |
|---|---|
| `CHRONOS2_PATH`, `CHRONOS2_REVISION` | Local weights and their commit id. Both are required |
| `TIMESFM_PATH`, `TIMESFM_REVISION` | The same for TimesFM |
| `TIMESFM_MAX_CONTEXT` | Most recent values TimesFM reads, 1024 by default. Set it to your history length, rounded up to a multiple of 32, to save time |
| `VALIDATED_MODELS` | `adapter@revision` pairs you have accepted. Responses then carry `"validated": true` |
| `MAX_INFLIGHT` | Simultaneous requests, 4 by default |
| `FORECAST_ARCHIVE` | Optional file that records every request and response |

The service never downloads weights while serving, and returns 503 if they are missing. It has no authentication: keep it on a private network.
