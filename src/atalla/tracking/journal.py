"""Append-only JSONL journal. Chosen over SQLite because a crash leaves a readable valid prefix and lines can be checked by hand.

Each line is ``{"e": <event>, "sha256": <canonical-event hash>}`` appended under an exclusive lock and fsynced before the call returns.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from .errors import JournalCorrupt, PayloadTooLarge, RunConflict
from .validation import MAX_EVENTS, canonical, check_event_size, digest


def read_events(path) -> tuple[list[dict], str | None]:
    """Validated events of a journal without creating or locking anything. Returns (events, corruption message or None)."""
    events: list[dict] = []
    try:
        handle = open(path, "rb")
    except OSError:
        return events, None
    with handle:
        for number, raw in enumerate(handle, 1):
            try:
                item = json.loads(raw)
                event, sha = item["e"], item["sha256"]
                if digest(event) != sha or event["seq"] != len(events) + 1:
                    raise ValueError("checksum or sequence")
            except (ValueError, KeyError, TypeError):
                return events, f"journal line {number} is damaged or truncated; {len(events)} valid event(s) before it were kept"
            events.append(event)
    return events, None


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self.corruption: str | None = None
        self.events = self._load()

    def _load(self) -> list[dict]:
        events: list[dict] = []
        with open(self.path, "rb") as handle:
            for number, raw in enumerate(handle, 1):
                try:
                    item = json.loads(raw)
                    event, sha = item["e"], item["sha256"]
                    if digest(event) != sha or event["seq"] != len(events) + 1:
                        raise ValueError("checksum or sequence")
                except (ValueError, KeyError, TypeError):
                    self.corruption = f"journal line {number} is damaged or truncated; {len(events)} valid event(s) before it were kept"
                    break
                events.append(event)
        return events

    def append(self, event: dict) -> tuple[dict, bool]:
        """Returns (stored event, duplicate). Same event_id and same body is a no-op; a different body is a conflict."""
        check_event_size(event)
        with open(self.path, "ab+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                self.events = self._load()      # another process may have appended
                if self.corruption:
                    raise JournalCorrupt(self.corruption + "; export the valid prefix or start a new run id")
                for known in self.events:
                    if known["event_id"] == event["event_id"]:
                        body = lambda e: {k: v for k, v in e.items() if k not in ("seq", "ts", "mono")}   # noqa: E731
                        if digest(body(known)) == digest(body(event)):
                            return known, True
                        raise RunConflict(f"event_id {event['event_id']!r} already holds different data; use a new event_id")
                if len(self.events) >= MAX_EVENTS:
                    raise PayloadTooLarge(f"run already has {MAX_EVENTS} events; start a new run")
                stored = {**event, "seq": len(self.events) + 1}
                handle.write(canonical({"e": stored, "sha256": digest(stored)}) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
                self.events.append(stored)
                return stored, False
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
