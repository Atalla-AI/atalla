"""Artifact hashing and provenance manifests."""

import datetime
import hashlib
import json
from pathlib import Path

MANIFEST_VERSION = "1.0"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def describe(path: Path, root: Path, kind: str, rows: int | None = None) -> dict:
    return {
        "path": path.relative_to(root).as_posix(),
        "kind": kind,
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def write_manifest(path: Path, body: dict) -> dict:
    manifest = {"manifest_version": MANIFEST_VERSION, "created_at": now(), **body}
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_manifest(manifest_path: str | Path, root: str | Path) -> list[str]:
    """Return a list of problems; empty means every artifact matches."""
    manifest = json.loads(Path(manifest_path).read_text())
    problems = []
    for item in manifest.get("artifacts", []):
        file = Path(root) / item["path"]
        if not file.is_file():
            problems.append(f"missing: {item['path']}")
        elif sha256_file(file) != item["sha256"]:
            problems.append(f"checksum mismatch: {item['path']}")
    return problems
