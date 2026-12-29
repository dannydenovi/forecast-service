"""UTC helpers. Every timestamp crossing a boundary is timezone-aware UTC."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta


def utcnow() -> datetime:
    return datetime.now(UTC)


def parse(value: str | datetime) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamp must carry a timezone")
    return dt.astimezone(UTC)


def iso(dt: datetime) -> str:
    dt = parse(dt)
    spec = "milliseconds" if dt.microsecond else "seconds"
    return dt.isoformat(timespec=spec).replace("+00:00", "Z")


def floor_grid(dt: datetime, step_s: int) -> datetime:
    epoch = int(parse(dt).timestamp())
    return datetime.fromtimestamp(epoch - epoch % step_s, UTC)


def steps(start: datetime, step_s: int, count: int) -> list[datetime]:
    return [start + timedelta(seconds=step_s * i) for i in range(count)]
