"""Export and validate a run bundle: ``run.json`` + ``events.jsonl`` + ``SHA256SUMS`` in one zip. Import never extracts to disk."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

from .errors import BundleRejected, SchemaUnsupported
from .validation import EVENT_SCHEMA, MAX_EVENTS, RUN_SCHEMA, digest

MEMBERS = ("run.json", "events.jsonl", "SHA256SUMS")
MAX_ZIP = 25 * 1024 * 1024
MAX_UNPACKED = 64 * 1024 * 1024
MAX_RATIO = 200


def build(path: Path, manifest: dict, journal_path: Path) -> Path:
    run_json = json.dumps(manifest, sort_keys=True, indent=1).encode()
    events = Path(journal_path).read_bytes()
    sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in (("run.json", run_json), ("events.jsonl", events))).encode()
    temporary = Path(f"{path}.{os.getpid()}.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in (("run.json", run_json), ("events.jsonl", events), ("SHA256SUMS", sums)):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    os.replace(temporary, path)
    return Path(path)


def validate(path: str | os.PathLike) -> dict:
    """Return ``{"run": manifest, "events": [...]}`` or raise BundleRejected. Reads members into memory with hard caps."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise BundleRejected("bundle must be a regular file")
    if path.stat().st_size > MAX_ZIP:
        raise BundleRejected(f"bundle larger than {MAX_ZIP // (1024 * 1024)} MiB")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise BundleRejected("not a valid zip file") from None
    with archive:
        infos = archive.infolist()
        if sorted(i.filename for i in infos) != sorted(MEMBERS):
            raise BundleRejected("bundle must contain exactly run.json, events.jsonl and SHA256SUMS")
        total = sum(i.file_size for i in infos)
        if total > MAX_UNPACKED or any(i.compress_size and i.file_size / i.compress_size > MAX_RATIO for i in infos):
            raise BundleRejected("bundle expands too much (size or compression ratio limit)")
        if any(((i.external_attr >> 16) & 0o170000) == 0o120000 for i in infos):
            raise BundleRejected("symbolic links are not allowed")
        data = {i.filename: archive.read(i) for i in infos}
    sums = {}
    for line in data["SHA256SUMS"].decode().splitlines():
        value, _, name = line.partition("  ")
        sums[name] = value
    for name in ("run.json", "events.jsonl"):
        if sums.get(name) != hashlib.sha256(data[name]).hexdigest():
            raise BundleRejected(f"{name} does not match SHA256SUMS")
    try:
        run = json.loads(data["run.json"])
    except ValueError:
        raise BundleRejected("run.json is not valid JSON") from None
    if not isinstance(run, dict) or not str(run.get("schema", "")).startswith("atalla.run/"):
        raise BundleRejected("run.json is not an Atalla run manifest")
    if run["schema"] != RUN_SCHEMA:
        raise SchemaUnsupported(f"bundle schema {run['schema']!r} is not supported by this SDK ({RUN_SCHEMA}); update atalla-ai or Studio")
    events = []
    for number, raw in enumerate(data["events.jsonl"].splitlines(), 1):
        if number > MAX_EVENTS:
            raise BundleRejected(f"more than {MAX_EVENTS} events")
        try:
            item = json.loads(raw)
            event = item["e"]
            if digest(event) != item["sha256"] or event["seq"] != number or event["run_id"] != run["run_id"]:
                raise ValueError
            if event["schema"] != EVENT_SCHEMA:
                raise SchemaUnsupported(f"event schema {event['schema']!r} is not supported")
        except SchemaUnsupported:
            raise
        except (ValueError, KeyError, TypeError):
            raise BundleRejected(f"events.jsonl line {number} is damaged, out of order or from another run") from None
        events.append(event)
    return {"run": run, "events": events}
