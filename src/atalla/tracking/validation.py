"""Canonical JSON, limits and redaction. Nothing here touches the network or a GPU."""

from __future__ import annotations

import hashlib
import json
import math
import re

from .errors import PayloadTooLarge, TrackingError

EVENT_SCHEMA = "atalla.run-event/1"
RUN_SCHEMA = "atalla.run/1"
ARTIFACT_SCHEMA = "atalla.artifact/1"
MAX_EVENT_BYTES = 256 * 1024
MAX_EVENTS = 50_000
MAX_TABLE_ROWS, MAX_TABLE_COLUMNS, MAX_STRING = 200, 50, 500
SECRET_KEY = re.compile(r"(token|secret|password|passwd|credential|api[_-]?key|connect[_-]?code|authorization)", re.I)
SECRET_VALUE = re.compile(r"(atalla1\.[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|pypi-[A-Za-z0-9_-]{20,})")
ABS_PATH = re.compile(r"(?<![\w.])/(?:[\w.@+-]+/)+[\w.@+-]*")


def scrub_string(text: str) -> str:
    text = SECRET_VALUE.sub("[REDACTED]", text)
    text = ABS_PATH.sub("[path]", text)
    return text[:MAX_STRING]


def scrub(value, *, depth: int = 0):
    """Redact secrets and absolute paths; reject non-finite numbers and unsupported types."""
    if depth > 6:
        raise TrackingError("value is nested too deeply")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TrackingError("non-finite number (NaN/inf) cannot be recorded; log it as null with a reason field instead")
        return value
    if isinstance(value, str):
        return scrub_string(value)
    if isinstance(value, (list, tuple)):
        if len(value) > 1000:
            raise PayloadTooLarge("list longer than 1000 items")
        return [scrub(item, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        if len(value) > 200:
            raise PayloadTooLarge("object with more than 200 keys")
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TrackingError("object keys must be strings")
            out[key[:120]] = "[REDACTED]" if SECRET_KEY.search(key) else scrub(item, depth=depth + 1)
        return out
    raise TrackingError(f"unsupported value type {type(value).__name__}; use numbers, strings, booleans, lists and objects")


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def metric_value(name: str, value):
    if not isinstance(name, str) or not name or len(name) > 120 or SECRET_KEY.search(name):
        raise TrackingError(f"metric name {name!r} is empty, too long or looks like a secret")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrackingError(f"metric {name!r} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise TrackingError(f"metric {name!r} is not finite; skip it or record a count of failures instead")
    return value


def check_event_size(event: dict) -> None:
    if len(canonical(event)) > MAX_EVENT_BYTES:
        raise PayloadTooLarge(f"event larger than {MAX_EVENT_BYTES // 1024} KiB")
