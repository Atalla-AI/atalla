"""Run: a local, durable record of one notebook execution. No network, no GPU, no background thread."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from .. import __version__
from . import bundle as _bundle
from .errors import RunConflict, RunStateError, TrackingError
from .journal import Journal
from .validation import (ARTIFACT_SCHEMA, EVENT_SCHEMA, MAX_TABLE_COLUMNS, MAX_TABLE_ROWS, RUN_SCHEMA, digest, metric_value, scrub,
                         scrub_string)

ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
STUDIO_IMPORT = "https://atalla-ai-studio.web.app/app/runs"
INFERENCE_KEYS = {"model_id", "revision", "engine", "ttft_s", "tokens_per_s", "input_tokens", "output_tokens", "wall_s", "stop_reason",
                  "provenance", "label"}
LABELS = {"measured", "synthetic", "unverified"}
SYNC_MODES = ("local", "browser_mirror")
_ACTIVE: list = []   # online runs of this process, newest last; never touched by offline runs


def active_run():
    """The newest unfinished online run of this process, or None. SDK operations record into it automatically."""
    for run in reversed(_ACTIVE):
        if run._manifest.get("status") == "RUNNING":
            return run
    return None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Run:
    def __init__(self, project: str, name: str, run_id: str, config: dict, tags: list, directory: Path, resume: str, sync_mode: str = "local"):
        self.project, self.name, self.id = project, name, run_id
        self.directory = directory
        self._manifest_path = directory / "run.json"
        self._journal = Journal(directory / "events.jsonl")
        existing = self._read_manifest()
        if existing:
            if resume == "never":
                raise RunConflict(f"run {run_id!r} already exists; pass resume='allow' or a new id")
            if existing["project"] != project:
                raise RunConflict(f"run {run_id!r} belongs to project {existing['project']!r}, not {project!r}; use a new id")
            self._manifest = existing
        else:
            if resume == "must":
                raise RunConflict(f"run {run_id!r} does not exist; nothing to resume")
            self._manifest = {"schema": RUN_SCHEMA, "run_id": run_id, "project": project, "name": name, "config": config, "tags": tags,
                              "status": "RUNNING", "sync_state": "LOCAL_ONLY" if sync_mode == "local" else "PENDING", "sync_mode": sync_mode, "created": _now(), "sdk": __version__}
            self._write_manifest()
        self._t0 = time.monotonic()
        if self._manifest.get("sync_mode") == "browser_mirror" and self._manifest.get("status") == "RUNNING":
            _ACTIVE.append(self)

    # -- manifest -----------------------------------------------------------------------------------------------------------
    def _read_manifest(self) -> dict | None:
        import json
        try:
            return json.loads(self._manifest_path.read_text())
        except (OSError, ValueError):
            return None

    def _write_manifest(self) -> None:
        import json
        temporary = self._manifest_path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self._manifest, sort_keys=True, indent=1))
        os.replace(temporary, self._manifest_path)

    @property
    def state(self) -> str:
        return self._manifest["status"]

    @property
    def url(self) -> str:
        if self._manifest.get("sync_mode") == "browser_mirror":
            from . import sync
            if sync.read_ack(self.directory) > 0:   # a link only once Studio has acknowledged a durable record
                return f"{STUDIO_IMPORT}/{self.id}"
        return STUDIO_IMPORT   # recorded runs are imported by the owner; there is no per-run URL until then

    # -- recording ----------------------------------------------------------------------------------------------------------
    def _emit(self, kind: str, data: dict, *, step: int | None = None, event_id: str | None = None) -> dict:
        if self.state != "RUNNING":
            raise RunStateError(f"run {self.id!r} is {self.state}; it accepts no more events")
        if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
            raise TrackingError("step must be a non-negative integer")
        data = scrub(data)
        body = {"schema": EVENT_SCHEMA, "run_id": self.id, "kind": kind, "step": step, "data": data}
        body["event_id"] = event_id or (digest(body)[:32] if step is not None else uuid.uuid4().hex)
        body["ts"], body["mono"] = _now(), round(time.monotonic() - self._t0, 6)
        stored, duplicate = self._journal.append(body)
        return {"seq": stored["seq"], "event_id": stored["event_id"], "duplicate": duplicate}

    def log(self, metrics: dict, step: int | None = None, event_id: str | None = None) -> dict:
        if not isinstance(metrics, dict) or not metrics:
            raise TrackingError("metrics must be a non-empty dict of name -> number")
        clean = {name: metric_value(name, value) for name, value in metrics.items()}
        return self._emit("metrics", clean, step=step, event_id=event_id)

    def log_table(self, name: str, columns: list, rows: list, step: int | None = None) -> dict:
        if len(columns) > MAX_TABLE_COLUMNS or len(rows) > MAX_TABLE_ROWS:
            raise TrackingError(f"tables are limited to {MAX_TABLE_COLUMNS} columns and {MAX_TABLE_ROWS} rows; log an aggregate instead")
        if any(len(row) != len(columns) for row in rows):
            raise TrackingError("every row must have one value per column")
        return self._emit("table", {"name": scrub_string(name), "columns": [scrub_string(str(c)) for c in columns],
                                    "rows": [list(row) for row in rows]}, step=step)

    def log_artifact(self, path: str, name: str, kind: str = "file") -> dict:
        target = Path(path)
        if target.is_symlink() or not target.is_file():
            raise TrackingError("artifact must be a regular file (symbolic links are refused)")
        sha, size = hashlib.sha256(), 0
        with open(target, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                sha.update(chunk)
                size += len(chunk)
        return self._emit("artifact", {"schema": ARTIFACT_SCHEMA, "name": scrub_string(name), "kind": scrub_string(kind),
                                       "file": target.name, "bytes": size, "sha256": sha.hexdigest(), "content_included": False})

    def log_report(self, summary: dict) -> dict:
        return self._emit("report", summary)

    def log_pipeline(self, result: dict) -> dict:
        """Record what ``Pipeline.execute`` measured. Counts and timings only; no rows."""
        if not isinstance(result, dict) or "history" not in result:
            raise TrackingError("log_pipeline expects the dict returned by Pipeline.execute()")
        keep = ("original_rows", "final_rows", "duplicates_removed", "rejected_total", "review_required", "backends", "warnings")
        steps = [{k: m.get(k) for k in ("node_id", "op", "backend", "fallback_reason", "rows_in", "rows_out", "rejected", "seconds", "duplicates")
                  if k in m} for m in result["history"]]
        flow = result.get("flow") or {}
        data = {k: result[k] for k in keep if k in result}
        data.update({"pipeline_id": result.get("pipeline_id"), "pii_candidates": result.get("pii_candidates"), "steps": steps,
                     "flow": {"nodes": flow.get("nodes", [])[:100], "links": flow.get("links", [])[:300]} if isinstance(flow, dict) else {}})
        return self._emit("pipeline", data)

    def log_gpu(self, session=None) -> dict:
        """Whole-device VRAM and utilization from nvidia-smi. Honest when there is no GPU."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
            name, total, used, util, driver = [part.strip() for part in out.splitlines()[0].split(",")]
            data = {"available": True, "device": name, "total_mib": int(total), "used_mib": int(used), "free_mib": int(total) - int(used),
                    "utilization_pct": int(util), "driver": driver, "scope": "whole_device"}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            data = {"available": False, "reason": "no NVIDIA GPU visible to this process"}
        if session is not None:
            data["session_alive"] = bool(getattr(session, "alive", lambda: False)())
        return self._emit("gpu", data)

    def log_inference(self, metrics: dict) -> dict:
        extra = set(metrics) - INFERENCE_KEYS
        if extra:
            raise TrackingError(f"unsupported inference field(s): {', '.join(sorted(extra))}; prompts and completions are never recorded")
        if metrics.get("label", "measured") not in LABELS:
            raise TrackingError(f"label must be one of {sorted(LABELS)}")
        return self._emit("inference", {"label": "measured", **metrics})

    # -- lifecycle ----------------------------------------------------------------------------------------------------------
    def flush(self) -> dict:
        return self.status()    # every event is fsynced on write; there is nothing buffered

    def finish(self, status: str = "FINISHED") -> dict:
        if status not in ("FINISHED", "FAILED", "INTERRUPTED"):
            raise TrackingError("status must be FINISHED, FAILED or INTERRUPTED")
        if self.state == "RUNNING":
            self._manifest.update(status=status, finished=_now())
            self._write_manifest()
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        return self.status()

    def summary(self) -> dict:
        series: dict[str, list] = {}
        for event in self._journal.events:
            if event["kind"] == "metrics":
                for key, value in event["data"].items():
                    series.setdefault(key, []).append(value)
        return {key: {"latest": v[-1], "min": min(v), "max": max(v), "count": len(v)} for key, v in series.items()}

    def status(self) -> dict:
        from . import sync
        self._journal._load()
        self._manifest = self._read_manifest() or self._manifest   # another process may have finished or acknowledged
        view = sync.sync_view(self.directory, self._manifest, len(self._journal.events))
        return {"run_id": self.id, "project": self.project, "state": self.state, "sync_state": view["sync_state"], "sync_mode": view["sync_mode"], "acked_seq": view["acked_seq"],
                "events": len(self._journal.events), "journal_ok": self._journal.corruption is None, "journal_problem": self._journal.corruption,
                "summary": self.summary()}

    def export_bundle(self, path: str | None = None) -> Path:
        target = Path(path) if path else self.directory / f"{self.id}.atalla-run.zip"
        manifest = {**self._manifest, "event_count": len(self._journal.events), "summary": self.summary()}
        return _bundle.build(target, manifest, self._journal.path)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if self.state == "RUNNING":
            self.finish("FAILED" if error else "FINISHED")
        return False


def init(project: str, name: str | None = None, id: str | None = None, config: dict | None = None, tags: list | None = None,
         mode: str = "offline", resume: str = "allow", directory: str | None = None) -> Run:
    if mode not in ("offline", "online"):
        raise TrackingError("mode must be 'offline' (local journal only) or 'online' (Studio may mirror this run while you are signed in)")
    if resume not in ("allow", "never", "must"):
        raise TrackingError("resume must be 'allow', 'never' or 'must'")
    if not isinstance(project, str) or not ID.match(project):
        raise TrackingError("project must be 1-64 characters: letters, digits, '.', '_' or '-'")
    run_id = id or uuid.uuid4().hex[:12]
    if not ID.match(run_id):
        raise TrackingError("id must be 1-64 characters: letters, digits, '.', '_' or '-'")
    from . import sync
    base = Path(directory) if directory else sync.runs_root(online=mode == "online")
    return Run(project, scrub_string(name or run_id), run_id, scrub(config or {}), [scrub_string(str(t)) for t in (tags or [])][:20],
               base / project / run_id, resume, sync_mode="browser_mirror" if mode == "online" else "local")
