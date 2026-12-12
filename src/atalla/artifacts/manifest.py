"""Artifact hashing and provenance manifests."""

import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath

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


def verify_manifest(manifest_path: str | Path, root: str | Path, strict: bool = False) -> list[str]:
    """Return a list of problems; empty means every artifact matches.

    Artifact paths come from the manifest, which may have been tampered with, so each one must be a
    relative path that stays inside ``root`` (symlinks are followed before the check).

    ``strict=True`` is the release gate: it additionally requires the known manifest version, a non-empty
    artifact list, a well-formed SHA-256 and a non-negative integer ``bytes`` on every entry. The default
    stays compatible with older manifests (a missing ``bytes`` is tolerated). Duplicate paths are always
    reported. Hashes detect corruption; they are not signatures.
    """
    try:
        manifest = json.loads(Path(manifest_path).read_text())
    except (OSError, ValueError) as error:
        return [f"unreadable manifest: {type(error).__name__}"]
    items = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(items, list):
        return ["manifest has no artifact list"]
    base = Path(root).resolve()
    problems = []
    if strict:
        if manifest.get("manifest_version") != MANIFEST_VERSION:
            problems.append(f"unsupported manifest_version: {manifest.get('manifest_version')!r}")
        if not items:
            problems.append("manifest lists no artifacts")
    seen = set()
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            if item["path"] in seen:
                problems.append(f"duplicate path: {item['path']}")
            seen.add(item["path"])
            if strict:
                digest, size = item.get("sha256"), item.get("bytes")
                if not (isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)):
                    problems.append(f"malformed sha256: {item['path']}")
                if not (isinstance(size, int) and not isinstance(size, bool) and size >= 0):
                    problems.append(f"missing or invalid bytes: {item['path']}")
        relative = item.get("path") if isinstance(item, dict) else None
        parts = PurePosixPath(relative).parts if isinstance(relative, str) else ()
        if not parts or relative.startswith("/") or "\\" in relative or ".." in parts:
            problems.append(f"unsafe path: {relative!r}")
            continue
        file = (base / relative).resolve()
        if base not in file.parents:
            problems.append(f"path escapes root: {relative}")
        elif not file.is_file():
            problems.append(f"missing: {relative}")
        elif sha256_file(file) != item.get("sha256"):
            problems.append(f"checksum mismatch: {relative}")
        elif "bytes" in item and file.stat().st_size != item["bytes"]:
            problems.append(f"size mismatch: {relative}")
    return problems
