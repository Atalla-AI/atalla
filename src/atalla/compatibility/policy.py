"""Plan verification: decide, before anything is installed, whether a pip dry-run report is safe.

The verifier never installs and never trusts `pip check` alone: pip does not check requirements that arrive
through extras (torch -> cuda-toolkit[nvjitlink]==13.0.2 -> nvidia-nvjitlink==13.0.88.*). It rebuilds the whole
requirement graph of baseline + additions, evaluates markers and extras to a fixed point, and refuses anything
that changes, replaces or breaks a baseline distribution. Unknown metadata is never accepted as proof.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from .inventory import canon

DEFAULT_HOSTS = ("pypi.org", "files.pythonhosted.org")
ACCEPT, BLOCKED, UNVERIFIED = "ACCEPT", "BLOCKED", "UNVERIFIED"


def marker_environment(snapshot: dict | None = None) -> dict:
    """Marker values for the target environment (the snapshot), not for the machine running the planner."""
    env = dict(default_environment())
    if snapshot:
        p = snapshot.get("platform", {})
        if p.get("python"):
            full = p["python"]
            env.update(python_full_version=full, python_version=".".join(full.split(".")[:2]))
        if p.get("machine"):
            env["platform_machine"] = p["machine"]
        if p.get("os"):
            env.update(platform_system=p["os"], sys_platform=p["os"].lower(), os_name="posix")
    env.update(implementation_name="cpython", platform_python_implementation="CPython")
    return env


@dataclass
class Dist:
    name: str
    version: str
    requires: list[str] | None
    extras_requested: set[str] = field(default_factory=set)


@dataclass
class Verdict:
    status: str
    violations: list[dict] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    additions: list[dict] = field(default_factory=list)
    chains: dict[str, list[str]] = field(default_factory=dict)
    preexisting: list[dict] = field(default_factory=list)

    def codes(self) -> set[str]:
        return {v["code"] for v in self.violations}

    def as_dict(self) -> dict:
        return {"status": self.status, "violations": self.violations, "unverified": self.unverified,
                "additions": self.additions, "preexisting": self.preexisting, "install_allowed": self.status == ACCEPT}


def classify_resolver_failure(text: str) -> str:
    """Resolver failure is a different thing from a network, availability, permission or hardware failure."""
    low = text.lower()
    if "resolutionimpossible" in low or "conflicting dependencies" in low:
        return "RESOLUTION_IMPOSSIBLE"
    if "no matching distribution" in low or "could not find a version" in low:
        return "NO_MATCHING_WHEEL"
    if any(s in low for s in ("connectionerror", "temporary failure in name resolution", "timed out", "max retries", "ssl")):
        return "NETWORK"
    if "permission denied" in low or "not writeable" in low or "externally-managed" in low:
        return "PERMISSION"
    if "cudaerrorinsufficientdriver" in low or "libcuda" in low or "undefined symbol" in low:
        return "HARDWARE_OR_ABI"
    return "UNKNOWN"


def _host_ok(url: str, hosts) -> bool:
    parts = urlsplit(url)
    return (parts.scheme == "https" and parts.hostname in hosts and parts.username is None
            and parts.password is None and parts.port in (None, 443))


def _dist_from_entry(entry: dict) -> Dist:
    meta = entry.get("metadata", {})
    return Dist(canon(meta.get("name", "")), meta.get("version", ""), meta.get("requires_dist") or [],
                {e.lower() for e in entry.get("requested_extras") or []})


def verify_plan(baseline: dict, report: dict, requested: list[str], *, marker_env: dict | None = None,
                hosts=DEFAULT_HOSTS, require_hashes: bool = True) -> Verdict:
    """`baseline` is a snapshot. `report` is the JSON of `pip install --dry-run --report`."""
    env = marker_environment(baseline) if marker_env is None else marker_env
    violations: list[dict] = []

    def violate(code, package, detail, chain=None):
        violations.append({"code": code, "package": package, "detail": detail, "chain": chain or [package]})

    final: dict[str, Dist] = {}
    for d in baseline["distributions"]:
        final[canon(d["name"])] = Dist(canon(d["name"]), d["version"], d.get("requires_dist"))
    base_names = set(final)

    additions: list[dict] = []
    in_report: set[str] = set()
    for entry in report.get("install", []):
        dist = _dist_from_entry(entry)
        if dist.name in in_report:
            violate("DUPLICATE_ENTRY", dist.name, "package appears more than once in the report (ambiguous metadata)")
            continue
        in_report.add(dist.name)
        try:
            Version(dist.version)
        except InvalidVersion:
            violate("INVALID_VERSION", dist.name or "?", f"version {dist.version!r}")
            continue
        if not dist.name:
            violate("INVALID_METADATA", "?", "report entry without a name")
            continue
        if dist.name in base_names:
            same = final[dist.name].version == dist.version
            violate("BASELINE_REPLACED" if same else "BASELINE_CHANGED", dist.name,
                    f"{final[dist.name].version} -> {dist.version}")
            continue
        info = entry.get("download_info", {})
        url = info.get("url", "")
        if entry.get("is_direct") or not _host_ok(url, hosts):
            violate("UNTRUSTED_ORIGIN", dist.name, "origin is not an allowlisted https index host")
        if not urlsplit(url).path.endswith(".whl"):
            violate("NOT_A_WHEEL", dist.name, "only prebuilt wheels are installable")
        if require_hashes and not (info.get("archive_info", {}).get("hashes", {}).get("sha256")
                                   or str(info.get("archive_info", {}).get("hash", "")).startswith("sha256=")):
            violate("HASH_MISSING", dist.name, "no sha256 for the wheel")
        if entry.get("is_yanked") or entry.get("metadata", {}).get("yanked"):
            violate("YANKED", dist.name, "release is yanked")
        final[dist.name] = dist
        additions.append({"name": dist.name, "version": dist.version})

    roots = []
    for spec in requested:
        try:
            req = Requirement(spec)
        except InvalidRequirement:
            violate("INVALID_REQUEST", spec, "not a valid requirement")
            continue
        root = canon(req.name)
        roots.append(root)
        if root not in final:
            violate("MISSING_REQUESTED", root, "the plan does not provide it")
        elif not req.specifier.contains(final[root].version, prereleases=True):
            violate("UNSATISFIED_REQUEST", root, f"{final[root].version} outside {req.specifier}")
        else:
            final[root].extras_requested |= {e.lower() for e in req.extras}

    preexisting: list[dict] = []
    unverified = sorted(n for n, d in final.items() if d.requires is None)
    parent: dict[str, str | None] = {r: None for r in roots if r in final}
    seen_edges: set[tuple[str, str, str]] = set()
    queue = deque(final)
    queued = set(final)
    while queue:  # fixed point: extras only grow, so cycles terminate
        name = queue.popleft()
        queued.discard(name)
        dist = final[name]
        for line in dist.requires or []:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                violate("INVALID_METADATA", name, f"unparsable requirement {line!r}")
                continue
            if req.marker is not None:
                contexts = [""] + sorted(dist.extras_requested)
                if not any(req.marker.evaluate({**env, "extra": e}) for e in contexts):
                    continue
            dep = canon(req.name)
            edge = (name, dep, str(req))
            first = edge not in seen_edges
            seen_edges.add(edge)
            if dep not in final:
                if first:
                    violate("MISSING_DEPENDENCY", dep, f"{name} requires {req}", _chain(parent, name) + [dep])
                continue
            if (first and name in base_names and dep in base_names and not dist.extras_requested
                    and not req.specifier.contains(final[dep].version, prereleases=True)):
                preexisting.append({"package": dep, "detail": f"{name} requires {req}, baseline has {final[dep].version}"})
            elif first and not req.specifier.contains(final[dep].version, prereleases=True):
                violate("UNSATISFIED_REQUIREMENT", dep, f"{name} requires {req}, plan keeps {final[dep].version}",
                        _chain(parent, name) + [dep])
            new_extras = {e.lower() for e in req.extras} - final[dep].extras_requested
            if new_extras:
                final[dep].extras_requested |= new_extras
                if dep not in queued:
                    queue.append(dep)
                    queued.add(dep)
            parent.setdefault(dep, name)

    status = BLOCKED if violations else (UNVERIFIED if unverified else ACCEPT)
    return Verdict(status, violations, unverified, additions, {}, preexisting)


def _chain(parent: dict, name: str) -> list[str]:
    chain, seen = [name], {name}
    while parent.get(chain[0]) and parent[chain[0]] not in seen:
        seen.add(parent[chain[0]])
        chain.insert(0, parent[chain[0]])
    return chain


def hashed_requirements(report: dict) -> list[str]:
    """`name==version --hash=sha256:...` lines for `--no-deps --require-hashes --only-binary=:all:` once verified."""
    lines = []
    for entry in report.get("install", []):
        meta, info = entry["metadata"], entry["download_info"]
        digest = info.get("archive_info", {}).get("hashes", {}).get("sha256") or \
            str(info.get("archive_info", {}).get("hash", "")).removeprefix("sha256=")
        if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
            raise ValueError(f"no sha256 for {meta.get('name')}")
        lines.append(f"{canon(meta['name'])}=={meta['version']} --hash=sha256:{digest}")
    return sorted(lines)
