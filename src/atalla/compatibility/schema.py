"""Dependency-free validators for the documents that cross repository boundaries."""

from __future__ import annotations

import hashlib
import json
import re

from .inventory import SNAPSHOT_SCHEMA, SOURCES, canon, fingerprint

EVIDENCE_SCHEMA = "atalla.gpu-evidence/1"
_SHA = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
GATES = ("CPU_ALPHA_READY", "MOLAB_NATIVE_GPU_VALIDATED", "CUVS_VALIDATED", "FULL_RAPIDS_VALIDATED",
         "GPU_BENCHMARK_VALIDATED", "NATIVE_SM120_VALIDATED")
_FORBIDDEN_KEYS = {"environ", "env", "hostname", "uuid", "token", "password", "secret", "api_key"}


def sha256_json(document: dict) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _walk_keys(value, path=""):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield f"{path}/{key}", key
            yield from _walk_keys(inner, f"{path}/{key}")
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from _walk_keys(inner, f"{path}[{index}]")


def validate_snapshot(document: dict) -> list[str]:
    """Return problems; an empty list means the snapshot is structurally valid and self-consistent."""
    problems: list[str] = []
    if not isinstance(document, dict) or document.get("schema") != SNAPSHOT_SCHEMA:
        return [f"schema must be {SNAPSHOT_SCHEMA}"]
    if document.get("source") not in SOURCES:
        problems.append("source must be one of " + ", ".join(SOURCES))
    dists = document.get("distributions")
    if not isinstance(dists, list) or not dists:
        return problems + ["distributions must be a non-empty list"]
    names = [canon(str(d.get("name", ""))) for d in dists]
    if "" in names:
        problems.append("distribution without a name")
    if len(set(names)) != len(names):
        problems.append("duplicate distribution names")
    if any(not isinstance(d.get("version"), str) or not d["version"] for d in dists):
        problems.append("distribution without a version")
    for path, key in _walk_keys(document):
        if key.lower() in _FORBIDDEN_KEYS:
            problems.append(f"forbidden key {path}")
    if document.get("fingerprint") != fingerprint(document):
        problems.append("fingerprint does not match the content")
    return problems


def validate_evidence(document: dict, *, snapshot: dict | None = None, sdk_commit: str | None = None) -> list[str]:
    """Reject fake, stale or mixed-identity GPU evidence. Never grants a gate; it only says whether the claim is admissible."""
    if not isinstance(document, dict) or document.get("schema") != EVIDENCE_SCHEMA:
        return [f"schema must be {EVIDENCE_SCHEMA}"]
    problems: list[str] = []
    gate = document.get("gate")
    if gate not in GATES:
        problems.append(f"gate must be one of {', '.join(GATES)}")
    if not _COMMIT.match(str(document.get("sdk_commit", ""))):
        problems.append("sdk_commit must be a 40-hex commit")
    elif sdk_commit and document["sdk_commit"] != sdk_commit:
        problems.append("sdk_commit does not match the expected commit (mixed identity)")
    if not _SHA.match(str(document.get("snapshot_fingerprint", ""))):
        problems.append("snapshot_fingerprint must be sha256 hex")
    elif snapshot is not None and document["snapshot_fingerprint"] != snapshot.get("fingerprint"):
        problems.append("snapshot_fingerprint does not match the supplied snapshot")
    if gate and gate != "CPU_ALPHA_READY":
        if document.get("hardware") not in {"gpu"}:
            problems.append("a GPU gate needs hardware == 'gpu'")
        if snapshot is not None and not (snapshot.get("gpu") and "error" not in snapshot["gpu"]):
            problems.append("a GPU gate needs a snapshot that observed a GPU")
        if snapshot is not None and snapshot.get("source") != "live-inventory":
            problems.append("a GPU gate needs a live inventory, not a historical or emulated one")
        backends = document.get("backends") or {}
        if not backends or any(str(b).lower() in {"numpy", "cpu", "fake", "stand-in"} for b in backends.values()):
            problems.append("GPU gates need real per-operation GPU backends (no CPU or stand-in backend)")
    checks = document.get("checks") or {}
    if not checks or not all(isinstance(v, dict) and {"passed", "total"} <= set(v) for v in checks.values()):
        problems.append("checks must map names to {passed,total}")
    elif any(v["passed"] != v["total"] for v in checks.values()) and document.get("result") == "PASS":
        problems.append("result PASS contradicts failed checks")
    if document.get("result") not in {"PASS", "FAIL"}:
        problems.append("result must be PASS or FAIL")
    for path, key in _walk_keys(document):
        if key.lower() in _FORBIDDEN_KEYS:
            problems.append(f"forbidden key {path}")
    return problems
