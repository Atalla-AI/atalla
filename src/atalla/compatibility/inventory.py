"""Read-only environment inventory: parse pip lists, collect the live environment, fingerprint it.

Nothing here installs anything or imports GPU libraries. Evidence is labelled by `source`:
`historical-pip-list` (names and versions only, metadata unknown), `live-inventory` (importlib.metadata,
includes Requires-Dist) or `emulated` (a test fixture, never evidence about a real machine).
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from importlib.util import find_spec

from packaging.version import InvalidVersion, Version

from .sanitize import sanitize

SNAPSHOT_SCHEMA = "atalla.env-snapshot/1"
SOURCES = ("historical-pip-list", "live-inventory", "emulated")
_CANON = re.compile(r"[-_.]+")
_ROW = re.compile(r"^(\S+)\s+(\S+)$")


class InventoryError(ValueError):
    """Malformed or inconsistent inventory input."""


def canon(name: str) -> str:
    """PEP 503 normalisation."""
    return _CANON.sub("-", name).lower()


def parse_pip_list(text: str) -> dict[str, str]:
    """Strictly parse `pip list` output. Rejects malformed rows, bad versions and duplicate names."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip() and not line.startswith("WARNING")]
    if len(lines) < 3 or not lines[0].startswith("Package") or set(lines[1].replace(" ", "")) != {"-"}:
        raise InventoryError("not pip list output (missing Package/Version header)")
    found: dict[str, str] = {}
    for line in lines[2:]:
        row = _ROW.match(line)
        if not row:
            raise InventoryError(f"malformed row: {line!r}")
        name, version = canon(row[1]), row[2]
        try:
            Version(version)
        except InvalidVersion as error:
            raise InventoryError(f"invalid version for {name}: {version!r}") from error
        if name in found:
            raise InventoryError(f"duplicate distribution after normalisation: {name}")
        found[name] = version
    return found


def parse_notebook_pip_list(path: str) -> dict[str, str]:
    """Extract the `pip list` table from an executed notebook (.ipynb) without executing anything."""
    with open(path, encoding="utf-8") as handle:
        notebook = json.load(handle)
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            if "Package" in text and "Version" in text:
                return parse_pip_list(text)
    raise InventoryError("no pip list output found in the notebook")


def stable_fields(snapshot: dict) -> dict:
    """The fields that identify an environment: no time, run id or paths."""
    platform_info = snapshot.get("platform", {})
    return {
        "python": platform_info.get("python"),
        "abi": platform_info.get("abi"),
        "machine": platform_info.get("machine"),
        "glibc": platform_info.get("glibc"),
        "pip": snapshot.get("tools", {}).get("pip"),
        "distributions": sorted((canon(d["name"]), d["version"]) for d in snapshot["distributions"]),
    }


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(snapshot: dict) -> str:
    """Version-level fingerprint: names, versions, Python/platform and pip. Unchanged since the first release."""
    return _digest(stable_fields(snapshot))


def requires_digest(requires) -> str | None:
    """None means the metadata is unknown; an empty list is a genuine, digestable 'no requirements'."""
    return None if requires is None else _digest(sorted(requires))


def metadata_fingerprint(snapshot: dict) -> str:
    """Changes when any dependency edge, extra, wheel tag set or RECORD digest changes, even if no version does."""
    rows = []
    for d in sorted(snapshot["distributions"], key=lambda d: canon(d["name"])):
        rows.append([canon(d["name"]), d["version"],
                     requires_digest(d.get("requires_dist")),
                     None if d.get("provides_extra") is None else sorted(d["provides_extra"]),
                     d.get("wheel_tags"), d.get("record_sha256")])
    return _digest(rows)


def environment_fingerprint(snapshot: dict) -> str:
    """Hardware and runtime identity: ABI, platform, GPU architecture, driver and the runtime API numbers actually observed."""
    gpu = snapshot.get("gpu") or {}
    runtime = snapshot.get("runtime") or {}
    return _digest({"platform": snapshot.get("platform"), "pip": snapshot.get("tools", {}).get("pip"),
                    "gpu": {k: gpu.get(k) for k in ("model", "compute_capability", "memory_mib", "driver")},
                    "runtime": {k: runtime.get(k) for k in ("driver_api", "runtime_api", "cupy")}})


def fingerprints(snapshot: dict) -> dict:
    return {"versions": fingerprint(snapshot), "metadata": metadata_fingerprint(snapshot),
            "environment": environment_fingerprint(snapshot)}


def seal(snapshot: dict) -> dict:
    snapshot["fingerprint"] = fingerprint(snapshot)
    snapshot["fingerprints"] = fingerprints(snapshot)
    return snapshot


def snapshot_from_versions(versions: dict[str, str], *, source: str, python: str | None = None,
                           abi: str | None = None, machine: str | None = None, glibc: str | None = None,
                           captured: str | None = None, note: str = "") -> dict:
    """Build a snapshot from names and versions only; every field that was not observed stays None."""
    if source not in SOURCES:
        raise InventoryError(f"unknown source {source!r}")
    snapshot = {
        "schema": SNAPSHOT_SCHEMA,
        "source": source,
        "captured": captured,
        "platform": {"python": python, "abi": abi, "machine": machine, "glibc": glibc, "os": None},
        "tools": {"pip": versions.get("pip"), "marimo": versions.get("marimo")},
        "distributions": [{"name": n, "version": v, "requires_dist": None, "provides_extra": None,
                           "metadata_digest": None, "wheel_tags": None, "record_sha256": None}
                          for n, v in sorted(versions.items())],
        "duplicates": [],
        "gpu": None,
        "runtime": None,
        "pip_check": None,
        "unknown": ["requires_dist", "provides_extra", "active_extras", "loaded_native_libraries", "gpu", "runtime"],
        "note": note,
    }
    return seal(snapshot)


def _glibc() -> str | None:
    name, version = platform.libc_ver()
    return version if name == "glibc" and version else None


def _run(args: list[str], timeout: int) -> tuple[int, str]:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603 - fixed argv, no shell
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, type(error).__name__
    return done.returncode, (done.stdout + done.stderr)[-4000:]


def _gpu() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    code, out = _run([exe, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"], 20)
    if code != 0 or not out.strip():
        return {"error": "nvidia-smi failed"}
    first = [part.strip() for part in out.strip().splitlines()[0].split(",")]
    if len(first) != 4:
        return {"error": "unexpected nvidia-smi output"}
    return {"model": first[0], "compute_capability": first[1], "memory_mib": first[2], "driver": first[3]}


_RUNTIME_PROBE = ("import json,cupy;print(json.dumps({'driver_api':cupy.cuda.runtime.driverGetVersion(),"
                  "'runtime_api':cupy.cuda.runtime.runtimeGetVersion(),'cupy':cupy.__version__}))")


def _runtime() -> dict | None:
    """Fresh same-interpreter probe, only when CuPy is installed. Reports loaded API numbers, not wheel names."""
    if find_spec("cupy") is None:
        return None
    code, out = _run([sys.executable, "-c", _RUNTIME_PROBE], 120)
    if code != 0:
        return {"error": "cupy import or runtime query failed", "tail": sanitize(out, 300)}
    return json.loads(out.strip().splitlines()[-1])


def collect_live(*, with_gpu: bool = True, with_pip_check: bool = False) -> dict:
    """Inventory the running interpreter's environment. Strictly read-only; no environment dump."""
    seen: dict[str, dict] = {}
    duplicates: list[str] = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        key = canon(name)
        requires = sorted(dist.requires or [])
        wheel = dist.read_text("WHEEL") or ""
        tags = sorted(line.split(":", 1)[1].strip() for line in wheel.splitlines() if line.startswith("Tag:")) or None
        raw_record = dist.read_text("RECORD")
        installer = (dist.read_text("INSTALLER") or "").strip().lower() or None
        direct = dist.read_text("direct_url.json")
        scheme = None
        if direct:   # only the URL SCHEME is kept (file, git+https, https ...); paths and credentials never enter a snapshot
            try:
                url = str(json.loads(direct).get("url", ""))
                scheme = url.split(":", 1)[0][:20] if ":" in url else "unknown"
            except (ValueError, AttributeError):
                scheme = "unparsable"
        record = {"name": key, "version": dist.version, "installer": installer, "direct_url_scheme": scheme, "requires_dist": requires,
                  "provides_extra": sorted(dist.metadata.get_all("Provides-Extra") or []),
                  "metadata_digest": requires_digest(requires), "wheel_tags": tags,
                  "record_sha256": hashlib.sha256(raw_record.encode()).hexdigest() if raw_record else None}
        if key in seen:
            duplicates.append(key)
            if seen[key]["version"] != record["version"]:
                seen[key].setdefault("conflicting_versions", []).append(record["version"])
            continue
        seen[key] = record
    versions = {k: v["version"] for k, v in seen.items()}
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    snapshot = snapshot_from_versions(versions, source="live-inventory", python=platform.python_version(), abi=abi,
                                      machine=platform.machine(), glibc=_glibc(),
                                      captured=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    snapshot["platform"]["os"] = platform.system()
    snapshot["distributions"] = [seen[k] for k in sorted(seen)]
    snapshot["duplicates"] = sorted(set(duplicates))
    snapshot["unknown"] = ["active_extras", "loaded_native_libraries"]
    if with_gpu:
        snapshot["gpu"] = _gpu()
        snapshot["runtime"] = _runtime()
    else:
        snapshot["unknown"] += ["gpu", "runtime"]
    if with_pip_check:
        code, out = _run([sys.executable, "-m", "pip", "check"], 300)
        snapshot["pip_check"] = {"exit": code, "lines": [sanitize(l, 300) for l in out.splitlines() if l][:50]}
    return seal(snapshot)


def versions_of(snapshot: dict) -> dict[str, str]:
    return {canon(d["name"]): d["version"] for d in snapshot["distributions"]}


def diff(before: dict, after: dict) -> dict:
    a, b = versions_of(before), versions_of(after)
    ma = {canon(d["name"]): d.get("metadata_digest") or requires_digest(d.get("requires_dist")) for d in before["distributions"]}
    mb = {canon(d["name"]): d.get("metadata_digest") or requires_digest(d.get("requires_dist")) for d in after["distributions"]}
    drift = sorted(n for n in a if n in b and a[n] == b[n] and ma.get(n) and mb.get(n) and ma[n] != mb[n])
    return {
        "metadata_changed_same_version": drift,
        "added": sorted(n for n in b if n not in a),
        "removed": sorted(n for n in a if n not in b),
        "changed": sorted((n, a[n], b[n]) for n in a if n in b and a[n] != b[n]),
        "identical": a == b and not drift,
    }
