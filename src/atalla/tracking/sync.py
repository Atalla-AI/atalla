"""Read side of online tracking: what Studio may read from a run, and the acknowledgement it sends back.

Nothing here opens a network connection. The notebook worker serves these functions through the typed relay routes
``tracking/runs``, ``tracking/events`` and ``tracking/ack``; a run is readable only if its author chose ``mode="online"``.
Reads never create files, never follow a path supplied by the caller, and return a projection (counts, timings, hashes), never
table rows, report bodies, file names, prompts or completions.
"""

from __future__ import annotations

import fcntl
import json
import hashlib
import threading
import secrets
import os
import re
from pathlib import Path

from .errors import TrackingError
from .journal import read_events
from .validation import digest

PROJECTION = "atalla.projection/2"
SAFE_INT = 2**53 - 1   # largest integer a JavaScript number holds exactly
INT_KEY = "$int64"
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MAX_BATCH, MAX_BATCH_BYTES, MAX_RUNS = 200, 400_000, 100
ACK_FILE = "sync.json"

_NUM = (int, float)


def wire(value, depth: int = 0):
    """Versioned wire form (atalla.projection/2): an integer a JavaScript number cannot hold exactly travels as ``{"$int64": "<decimal string>"}``.
    Everything else is unchanged. Without this, money in cents, counts and ids above 2**53 would be silently rounded by the browser's JSON parser."""
    if depth > 8:
        return None
    if isinstance(value, bool) or value is None or isinstance(value, (str, float)):
        return value
    if isinstance(value, int):
        return value if abs(value) <= SAFE_INT else {INT_KEY: str(value)}
    if isinstance(value, list):
        return [wire(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {k: wire(v, depth + 1) for k, v in value.items()}
    return None


def unwire(value):
    """Inverse of :func:`wire` (used by tests and by anything reading a mirrored record in Python)."""
    if isinstance(value, dict):
        if set(value) == {INT_KEY} and isinstance(value[INT_KEY], str):
            return int(value[INT_KEY])
        return {k: unwire(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unwire(v) for v in value]
    return value


def runs_root(online: bool = False) -> Path:
    """Offline runs keep the historic ``atalla-runs`` default. Online runs live in a private per-user folder both the notebook and the worker can find."""
    override = os.environ.get("ATALLA_RUNS_DIR")
    if override:
        return Path(override)
    if not online:
        return Path("atalla-runs")
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "atalla" / "runs"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    return base


# -- acknowledgement ---------------------------------------------------------------------------------------------------------
def read_ack(directory: Path) -> int:
    try:
        return int(json.loads((Path(directory) / ACK_FILE).read_text()).get("acked_seq", 0))
    except (OSError, ValueError, AttributeError):
        return 0


_ACK_LOCKS: dict[str, threading.Lock] = {}
_ACK_LOCKS_GUARD = threading.Lock()


def _thread_lock(directory: Path) -> threading.Lock:
    with _ACK_LOCKS_GUARD:
        return _ACK_LOCKS.setdefault(str(Path(directory).resolve()), threading.Lock())


def write_ack(directory: Path, seq: int, last_seq: int) -> int:
    """Monotonic and atomic: an acknowledgement never goes backwards and never passes the journal, whichever thread or process
    sends it first. The read-compare-write runs under a per-run thread lock plus an advisory file lock (other processes)."""
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise TrackingError("seq must be a non-negative integer")
    if seq > last_seq:
        raise TrackingError(f"cannot acknowledge seq {seq}: the journal has {last_seq} event(s)")
    directory = Path(directory)
    with _thread_lock(directory):
        lock_fd = os.open(directory / ".ack.lock", os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            current = read_ack(directory)
            if seq <= current:
                return current
            target = directory / ACK_FILE
            temporary = directory / f".{ACK_FILE}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"   # unique per writer
            try:
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as handle:
                    json.dump({"acked_seq": seq}, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
            except BaseException:
                try:
                    os.unlink(temporary)    # a failed write leaves no litter and the old acknowledgement intact; the caller may retry
                except OSError:
                    pass
                raise
            return seq
        finally:
            os.close(lock_fd)


def sync_view(directory: Path, manifest: dict, events: int) -> dict:
    mode = manifest.get("sync_mode", "local")
    acked = read_ack(directory) if mode == "browser_mirror" else 0
    if mode == "local":
        state = "LOCAL_ONLY"
    else:
        state = "SYNCED" if acked >= events and events > 0 and manifest.get("status") != "RUNNING" else "PENDING"
        if acked >= events and manifest.get("status") == "RUNNING":
            state = "PENDING"   # still running: more events will come, so it is not complete
    return {"sync_mode": mode, "sync_state": state, "acked_seq": acked}


# -- projection --------------------------------------------------------------------------------------------------------------
def _pick(data, keys):
    return {k: data[k] for k in keys if isinstance(data, dict) and k in data and (data[k] is None or isinstance(data[k], (str, bool) + _NUM))}


def _label(data, labels: bool) -> dict:
    """Object and file names are not mirrored by default: a name may be derived from a file name or path. Studio gets a stable hash
    to correlate by; the plain name travels only for runs started with the explicit ``share-labels`` tag."""
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str):
        return {}
    return {"name": name} if labels else {"name_sha256": hashlib.sha256(name.encode()).hexdigest()[:16]}


def project_event(event: dict, labels: bool = False) -> dict:
    """The part of one journal event Studio may mirror. Every event is kept (so sequence numbers stay contiguous); its payload may be reduced."""
    kind, data = event.get("kind"), event.get("data")
    out: dict | None
    if kind == "metrics" and isinstance(data, dict):
        out = {k: v for k, v in data.items() if isinstance(v, _NUM) and not isinstance(v, bool)}
    elif kind == "gpu":
        out = _pick(data, ("available", "device", "total_mib", "used_mib", "free_mib", "utilization_pct", "driver", "scope", "session_alive", "reason"))
    elif kind == "inference":
        out = _pick(data, ("label", "model_id", "revision", "engine", "ttft_s", "tokens_per_s", "input_tokens", "output_tokens", "wall_s", "stop_reason", "provenance"))
    elif kind == "operation":
        out = _pick(data, ("method", "ok", "seconds", "error_code", "backend"))
        for key in ("inputs", "outputs"):
            refs = (data or {}).get(key)
            if isinstance(refs, list):
                out[key] = [{**_pick(r, ("id", "version", "kind", "rows")), **_label(r, labels)} for r in refs[:8] if isinstance(r, dict)]
    elif kind == "step":
        out = _pick(data, ("node", "op", "state", "seconds", "workflow"))
    elif kind == "pipeline" and isinstance(data, dict):
        out = _pick(data, ("original_rows", "final_rows", "duplicates_removed", "rejected_total", "review_required", "pipeline_id", "pii_candidates"))
        out["steps"] = [_pick(s, ("node_id", "op", "backend", "rows_in", "rows_out", "rejected", "seconds", "duplicates")) for s in (data.get("steps") or [])[:50] if isinstance(s, dict)]
    elif kind == "table" and isinstance(data, dict):
        out = {**_label(data, labels), "columns": len(data.get("columns") or []), "row_count": len(data.get("rows") or [])}   # shape only, never the rows
    elif kind == "artifact" and isinstance(data, dict):
        out = {**_pick(data, ("kind", "bytes", "sha256", "content_included")), **_label(data, labels)}   # no file name or path
    else:
        out = None   # reports and unknown kinds are not mirrored
    return {"seq": event["seq"], "event_id": event["event_id"], "kind": kind, "step": event.get("step"), "ts": event.get("ts"), "mono": event.get("mono"),
            "sha256": digest(event), "projection": PROJECTION, "data": wire(out) if out is not None else None}


# -- the three routes --------------------------------------------------------------------------------------------------------
def _manifest(directory: Path) -> dict | None:
    try:
        value = json.loads((directory / "run.json").read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _locate(root: Path, project: str, run_id: str) -> Path:
    if not (isinstance(project, str) and isinstance(run_id, str) and ID.match(project) and ID.match(run_id)):
        raise TrackingError("project and run must be 1-64 characters: letters, digits, '.', '_' or '-'")
    directory = root / project / run_id
    if directory.is_symlink() or not directory.is_dir():
        raise LookupError("no such run")
    return directory


def list_runs(root: Path) -> dict:
    items = []
    try:
        projects = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and ID.match(p.name)]
    except OSError:
        projects = []
    for project in projects:
        for directory in (d for d in project.iterdir() if d.is_dir() and not d.is_symlink() and ID.match(d.name)):
            manifest = _manifest(directory)
            if not manifest or manifest.get("sync_mode") != "browser_mirror":
                continue   # offline runs are never offered to Studio
            events, problem = read_events(directory / "events.jsonl")
            view = sync_view(directory, manifest, len(events))
            items.append({"run_id": manifest.get("run_id"), "project": manifest.get("project"), "name": manifest.get("name"), "status": manifest.get("status"),
                          "created": manifest.get("created"), "finished": manifest.get("finished"), "sdk": manifest.get("sdk"), "tags": manifest.get("tags", [])[:20],
                          "config_keys": sorted(manifest.get("config", {}))[:50], "events": len(events), "journal_ok": problem is None, **view})
    items.sort(key=lambda r: r.get("created") or "", reverse=True)
    return {"schema": "atalla.run-list/1", "runs": items[:MAX_RUNS], "truncated": len(items) > MAX_RUNS}


def read_batch(root: Path, project: str, run_id: str, after: int = 0, limit: int = MAX_BATCH) -> dict:
    if isinstance(after, bool) or not isinstance(after, int) or after < 0:
        raise TrackingError("after must be a non-negative integer")
    directory = _locate(root, project, run_id)
    manifest = _manifest(directory)
    if not manifest or manifest.get("sync_mode") != "browser_mirror":
        raise PermissionError("this run was created offline and is not shared with Studio")
    events, problem = read_events(directory / "events.jsonl")
    limit = max(1, min(int(limit), MAX_BATCH))
    batch, size = [], 0
    for event in events[after:after + limit]:
        item = projected = project_event(event, labels="share-labels" in (manifest.get("tags") or []))
        size += len(json.dumps(item, separators=(",", ":")))
        if batch and size > MAX_BATCH_BYTES:
            break
        batch.append(projected)
    nxt = after + len(batch)
    view = sync_view(directory, manifest, len(events))
    return {"schema": "atalla.run-events/1", "run_id": run_id, "project": project, "after": after, "events": batch, "next": nxt, "last_seq": len(events),
            "more": nxt < len(events), "status": manifest.get("status"), "journal_ok": problem is None, "journal_problem": problem, **view}


def acknowledge(root: Path, project: str, run_id: str, seq: int) -> dict:
    directory = _locate(root, project, run_id)
    manifest = _manifest(directory)
    if not manifest or manifest.get("sync_mode") != "browser_mirror":
        raise PermissionError("this run was created offline and is not shared with Studio")
    events, _ = read_events(directory / "events.jsonl")
    acked = write_ack(directory, seq, len(events))
    return {"run_id": run_id, **sync_view(directory, manifest, len(events)), "acked_seq": acked, "last_seq": len(events)}
