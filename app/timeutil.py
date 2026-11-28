"""UTC timestamp helpers.

All persisted timestamps use one canonical format so that lexical ordering in
SQLite equals chronological ordering:

    2026-11-28T10:00:00.000000+00:00

Internally, durations are handled in integer microseconds.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_utc(value: datetime) -> datetime:
    """Normalise to UTC and microsecond precision."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a UTC offset")
    return value.astimezone(timezone.utc).replace(microsecond=value.microsecond)


def to_us(value: datetime) -> int:
    delta = to_utc(value) - EPOCH
    # Exact integer arithmetic; the float result of timedelta division could
    # lose precision for dates far from the epoch.
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def format_us(value_us: int) -> str:
    return (EPOCH + timedelta(microseconds=value_us)).isoformat(timespec="microseconds")


def format_dt(value: datetime) -> str:
    return to_utc(value).isoformat(timespec="microseconds")


def parse_us(value: str) -> int:
    return to_us(datetime.fromisoformat(value))
