"""Date helpers: everything is epoch milliseconds (UTC) internally."""
import math
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MS = timedelta(milliseconds=1)
_FIXED = re.compile(r"^(\d+)(ms|s|m|h|d)$")
_FIXED_MS = {"ms": 1, "s": 1000, "m": 60_000, "h": 3_600_000, "d": 86_400_000}
CALENDAR_UNITS = ("minute", "hour", "day", "week", "month", "quarter", "year")
_STEP_MS = {"minute": 60_000, "hour": 3_600_000, "day": 86_400_000, "week": 7 * 86_400_000}


def parse_date(v) -> int:
    """epoch millis from: int/float epoch millis, datetime/date, ISO-8601 string
    (naive values are taken as UTC)."""
    if isinstance(v, bool):
        raise ValueError(f"not a date: {v!r}")
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(v):
            raise ValueError(f"not a date: {v!r}")
        return int(v)
    if isinstance(v, str):
        s = v.strip()
        if s.endswith(("Z", "z")):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            raise ValueError(f"unparseable date {v!r} (use ISO-8601 or epoch millis)") from None
    elif isinstance(v, datetime):
        dt = v
    elif isinstance(v, date):
        dt = datetime(v.year, v.month, v.day)
    else:
        raise ValueError(f"not a date: {v!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt - _EPOCH) // _MS


def format_millis(ms: int) -> str:
    return (_EPOCH + timedelta(milliseconds=int(ms))).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_fixed_interval(s: str) -> int:
    m = _FIXED.match(str(s))
    if not m or int(m.group(1)) == 0:
        raise ValueError(f"fixed_interval must look like 500ms, 30s, 15m, 6h or 7d, got {s!r}")
    return int(m.group(1)) * _FIXED_MS[m.group(2)]


def calendar_floor(vals: np.ndarray, unit: str) -> np.ndarray:
    """Start (epoch millis) of the calendar bucket holding each value. Weeks start Monday."""
    if unit in ("minute", "hour", "day"):
        return (vals // _STEP_MS[unit]) * _STEP_MS[unit]
    if unit == "week":
        day = vals // 86_400_000                      # 1970-01-01 was a Thursday
        return (day - ((day + 3) % 7)) * 86_400_000
    t = vals.astype("datetime64[ms]")
    if unit == "month":
        return t.astype("datetime64[M]").astype("datetime64[ms]").astype(np.int64)
    if unit == "quarter":
        mo = t.astype("datetime64[M]").astype(np.int64)
        return (mo - (mo % 3)).astype("datetime64[M]").astype("datetime64[ms]").astype(np.int64)
    if unit == "year":
        return t.astype("datetime64[Y]").astype("datetime64[ms]").astype(np.int64)
    raise ValueError(f"unknown calendar unit {unit}")


def next_calendar_bucket(key_ms: int, unit: str) -> int:
    if unit in _STEP_MS:
        return key_ms + _STEP_MS[unit]
    t = np.datetime64(int(key_ms), "ms")
    if unit == "month":
        return int((t.astype("datetime64[M]") + 1).astype("datetime64[ms]").astype(np.int64))
    if unit == "quarter":
        return int((t.astype("datetime64[M]") + 3).astype("datetime64[ms]").astype(np.int64))
    return int((t.astype("datetime64[Y]") + 1).astype("datetime64[ms]").astype(np.int64))
