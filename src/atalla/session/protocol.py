"""Framing and typed errors shared by the persistent GPU session processes (``atalla.session/1``).

Messages are length-prefixed JSON over a Unix socket (client to supervisor) or a pipe (supervisor to worker). No pickle, no code, no device
pointers cross a process boundary.
"""

from __future__ import annotations

import json
import struct

from ..exceptions import AtallaError

PROTOCOL = "atalla.session/1"
MAX_FRAME = 8_000_000
CODES = ("NOT_READY", "STALE_HANDLE", "OUT_OF_BUDGET", "EXPIRED", "CANCELLED", "AUTH_REQUIRED", "VERSION_MISMATCH", "BAD_REQUEST", "BUSY",
         "TIMEOUT", "WORKER_LOST", "FAILED")


class SessionError(AtallaError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code if code in CODES else "FAILED", message


def send(stream, value: dict) -> None:
    body = json.dumps(value, separators=(",", ":"), default=str).encode()
    if len(body) > MAX_FRAME:
        raise SessionError("BAD_REQUEST", f"message larger than {MAX_FRAME} bytes")
    stream.write(struct.pack(">I", len(body)) + body)
    stream.flush()


def receive(stream) -> dict | None:
    """The next message, or None when the other side closed the stream."""
    header = _exactly(stream, 4)
    if header is None:
        return None
    size = struct.unpack(">I", header)[0]
    if size > MAX_FRAME:
        raise SessionError("BAD_REQUEST", "frame too large")
    body = _exactly(stream, size)
    if body is None:
        return None
    value = json.loads(body)
    if not isinstance(value, dict):
        raise SessionError("BAD_REQUEST", "a message must be an object")
    return value


def _exactly(stream, size: int) -> bytes | None:
    parts, left = [], size
    while left:
        chunk = stream.read(left)
        if not chunk:
            return None
        parts.append(chunk)
        left -= len(chunk)
    return b"".join(parts)
