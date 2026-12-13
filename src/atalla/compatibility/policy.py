"""Plan verification: decide, before anything is installed, whether a pip dry-run report is safe.

The verifier never installs and never trusts `pip check` alone: pip does not check requirements that arrive
through extras (torch -> cuda-toolkit[nvjitlink]==13.0.2 -> nvidia-nvjitlink==13.0.88.*). It rebuilds the whole
requirement graph of baseline + additions, evaluates markers and extras to a fixed point, and refuses anything
that changes, replaces or breaks a baseline distribution. Unknown metadata is never accepted as proof.

Invariant: `baseline_unchanged` is true only if no baseline distribution is changed, replaced or removed.
Extras-derived inconsistencies inside the baseline count as plan problems (conservative); inconsistencies between
two retained packages that do not involve the plan's requirement closure are recorded as `preexisting` only.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .inventory import canon

DEFAULT_HOSTS = ("pypi.org", "files.pythonhosted.org")
NVIDIA_HOST = "pypi.nvidia.com"
# Names that may legitimately come from the official NVIDIA index. Anything else served by that host is name confusion.
NVIDIA_NAME = re.compile(r"^(nvidia-|cuda-|libcu|librmm|libraft|libcuvs|libucx|libkvikio|pylibraft|pylibcugraph|pylibcudf|rmm-|rmm$|"
                         r"cudf|cuml|cugraph|cuvs|dask-cudf|raft-dask|rapids-|ucx|ucxx|kvikio|distributed-ucxx|nx-cugraph|cucim)")
ACCEPT, BLOCKED, UNVERIFIED = "ACCEPT", "BLOCKED", "UNVERIFIED"
MARKER_VARS = ("implementation_name", "implementation_version", "os_name", "platform_machine",
               "platform_python_implementation", "platform_release", "platform_system", "platform_version",
               "python_full_version", "python_version", "sys_platform")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def marker_environment(snapshot: dict | None = None) -> dict:
    """Marker values for the *target* environment only. A field the snapshot did not observe is absent, never
    borrowed from the machine running the planner; markers that need an absent field are undeterminable."""
    env: dict[str, str] = {}
    p = (snapshot or {}).get("platform", {})
    if p.get("python"):
        full = p["python"]
        env.update(python_full_version=full, python_version=".".join(full.split(".")[:2]))
        if str(p.get("abi", "")).startswith("cp"):
            env.update(implementation_name="cpython", platform_python_implementation="CPython", implementation_version=full)
    if p.get("machine"):
        env["platform_machine"] = p["machine"]
    if p.get("os") == "Linux":
        env.update(platform_system="Linux", sys_platform="linux", os_name="posix")
    elif p.get("os"):
        env["platform_system"] = p["os"]
    return env


def marker_state(marker, env: dict, extra: str):
    """True / False, or None when the marker needs a target field that was not observed."""
    needed = {v for v in MARKER_VARS if re.search(rf"\b{v}\b", str(marker))}
    if needed - set(env):
        return None
    full = {name: "" for name in MARKER_VARS}  # overrides packaging's host defaults completely
    full.update(env)
    full["extra"] = extra
    return marker.evaluate(full)


def supported_wheel_tags(platform: dict):
    """Predicate over (interpreter, abi, platform) wheel tags for the target, or None if the target is not known well enough."""
    py, machine, glibc = platform.get("python"), platform.get("machine"), platform.get("glibc")
    if not py or not str(platform.get("abi", "")).startswith("cp"):
        return None
    minor = int(py.split(".")[1])
    glibc_minor = int(glibc.split(".")[1]) if glibc and glibc.count(".") >= 1 else None

    def interpreter_ok(interp, abi):
        if interp == "py3" or (interp.startswith("py3") and interp[3:].isdigit() and int(interp[3:]) <= minor):
            return abi == "none"
        if interp == f"cp3{minor}":
            return abi in ("none", f"cp3{minor}", "abi3")
        if interp.startswith("cp3") and interp[3:].isdigit() and int(interp[3:]) <= minor:
            return abi == "abi3"
        return False

    def platform_ok(plat):
        if plat == "any":
            return True
        if machine is None:
            return None
        if plat == f"linux_{machine}":
            return True
        legacy = {"manylinux1": "x86_64", "manylinux2010": "x86_64", "manylinux2014": machine}
        for prefix, arch in legacy.items():
            if plat == f"{prefix}_{machine}" and arch == machine:
                return True
        m = re.fullmatch(r"manylinux_(\d+)_(\d+)_(\w+)", plat)
        if m and m[3] == machine:
            return None if glibc_minor is None else (m[1] == "2" and int(m[2]) <= glibc_minor)
        return False

    def check(tag):
        if not interpreter_ok(tag.interpreter, tag.abi):
            return False
        return platform_ok(tag.platform)
    return check


@dataclass
class Dist:
    name: str
    version: str
    requires: list[str] | None
    extras_requested: set[str] = field(default_factory=set)
    provides_extra: list[str] | None = None


@dataclass
class Verdict:
    status: str
    violations: list[dict] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    additions: list[dict] = field(default_factory=list)
    chains: dict[str, list[str]] = field(default_factory=dict)
    preexisting: list[dict] = field(default_factory=list)
    artifact_digest: str | None = None
    marker_fields_known: list[str] = field(default_factory=list)
    nvidia_index_used: bool = False

    def codes(self) -> set[str]:
        return {v["code"] for v in self.violations}

    @property
    def baseline_unchanged(self) -> bool:
        return not (self.codes() & {"BASELINE_CHANGED", "BASELINE_REPLACED"})

    def as_dict(self) -> dict:
        return {"status": self.status, "violations": self.violations, "unverified": self.unverified,
                "additions": self.additions, "preexisting": self.preexisting, "baseline_unchanged": self.baseline_unchanged,
                "artifact_digest": self.artifact_digest, "marker_fields_known": self.marker_fields_known,
                "nvidia_index_used": self.nvidia_index_used, "install_allowed": self.status == ACCEPT}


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


def sha256_of(info: dict) -> str | None:
    archive = info.get("archive_info", {})
    return archive.get("hashes", {}).get("sha256") or (str(archive.get("hash", "")).removeprefix("sha256=")
                                                      if str(archive.get("hash", "")).startswith("sha256=") else None)


def _dist_from_entry(entry: dict) -> Dist:
    meta = entry.get("metadata", {})
    return Dist(canon(str(meta.get("name", ""))), str(meta.get("version", "")), meta.get("requires_dist"),
                {e.lower() for e in entry.get("requested_extras") or []}, meta.get("provides_extra"))


def verify_plan(baseline: dict, report: dict, requested: list[str], *, marker_env: dict | None = None,
                hosts=DEFAULT_HOSTS, nvidia_index: bool = False, require_hashes: bool = True) -> Verdict:
    """`baseline` is a snapshot. `report` is the JSON of `pip install --dry-run --report`."""
    env = marker_environment(baseline) if marker_env is None else marker_env
    violations: list[dict] = []
    undetermined: list[str] = []

    def violate(code, package, detail, chain=None):
        violations.append({"code": code, "package": package, "detail": detail, "chain": chain or [package]})

    final: dict[str, Dist] = {}
    for d in baseline["distributions"]:
        final[canon(d["name"])] = Dist(canon(d["name"]), d["version"], d.get("requires_dist"), set(), d.get("provides_extra"))
    base_names = set(final)
    tag_ok = supported_wheel_tags(baseline.get("platform", {}))
    py_full = baseline.get("platform", {}).get("python")
    target_unknown: set[str] = set()
    nvidia_used = False

    additions: list[dict] = []
    hashes: list[str] = []
    in_report: set[str] = set()
    for entry in report.get("install", []):
        meta = entry.get("metadata", {})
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
        # metadata must be present and well-formed; an absent field is unknown, an empty list is a real "no requirements"
        if "requires_dist" not in meta and "metadata_version" not in meta:
            violate("METADATA_UNAVAILABLE", dist.name, "no Requires-Dist information in the report (unknown, not empty)")
        elif dist.requires is not None and (not isinstance(dist.requires, list) or not all(isinstance(r, str) for r in dist.requires)):
            violate("MALFORMED_METADATA", dist.name, "requires_dist must be a list of strings")
            dist.requires = []
        elif dist.requires is None:
            dist.requires = []  # key absent but metadata_version present: pip omits empty Requires-Dist
        if dist.provides_extra is not None and (not isinstance(dist.provides_extra, list)
                                                or len(set(map(str.lower, map(str, dist.provides_extra)))) != len(dist.provides_extra)):
            violate("MALFORMED_METADATA", dist.name, "provides_extra is not a list of unique names")
            dist.provides_extra = None
        info = entry.get("download_info", {})
        url = info.get("url", "")
        allowed = tuple(hosts)
        if nvidia_index and NVIDIA_NAME.match(dist.name):
            allowed += (NVIDIA_HOST,)
        if entry.get("is_direct") or not _host_ok(url, allowed):
            violate("UNTRUSTED_ORIGIN", dist.name, "origin is not an allowlisted https index host for this package")
        elif urlsplit(url).hostname == NVIDIA_HOST:
            nvidia_used = True
        path = urlsplit(url).path
        if not path.endswith(".whl"):
            violate("NOT_A_WHEEL", dist.name, "only prebuilt wheels are installable")
        else:
            try:
                wname, wversion, _, wtags = parse_wheel_filename(path.rsplit("/", 1)[-1])
            except InvalidWheelFilename:
                violate("INVALID_WHEEL_NAME", dist.name, "wheel file name does not parse")
            else:
                if canon(str(wname)) != dist.name or wversion != Version(dist.version):
                    violate("WHEEL_IDENTITY_MISMATCH", dist.name, "wheel file name disagrees with the metadata name/version")
                if tag_ok is None:
                    target_unknown.add("target-wheel-tags")
                else:
                    states = [tag_ok(t) for t in wtags]
                    if not any(s is True for s in states):
                        if any(s is None for s in states):
                            target_unknown.add("target-wheel-tags")
                        else:
                            violate("WHEEL_INCOMPATIBLE", dist.name,
                                    "no wheel tag matches the target Python ABI and platform: " +
                                    ", ".join(sorted(f"{t.interpreter}-{t.abi}-{t.platform}" for t in wtags)))
        requires_python = meta.get("requires_python")
        if requires_python and py_full:
            try:
                if not SpecifierSet(requires_python).contains(py_full, prereleases=True):
                    violate("PYTHON_REQUIRES", dist.name, f"requires Python {requires_python}, target is {py_full}")
            except InvalidSpecifier:
                violate("MALFORMED_METADATA", dist.name, "requires_python is not a valid specifier")
        digest = sha256_of(info)
        if require_hashes and not digest:
            violate("HASH_MISSING", dist.name, "no sha256 for the wheel")
        elif digest and not _SHA256.fullmatch(digest):
            violate("HASH_INVALID", dist.name, "sha256 must be 64 lowercase hex characters")
        elif digest:
            hashes.append(f"{dist.name}=={dist.version}:{digest}")
        if entry.get("is_yanked") or meta.get("yanked"):
            violate("YANKED", dist.name, "release is yanked")
        final[dist.name] = dist
        additions.append({"name": dist.name, "version": dist.version, "sha256": digest})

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

    def check_extras(name, extras):
        known = final[name].provides_extra
        if known is not None:
            missing = sorted(e for e in extras if e not in {k.lower() for k in known})
            if missing:
                violate("UNKNOWN_EXTRA", name, f"package does not provide extra(s) {missing}")
    for root in roots:
        if root in final:
            check_extras(root, final[root].extras_requested)

    unverified = sorted(n for n, d in final.items() if d.requires is None)
    preexisting: list[dict] = []
    graph: dict[str, set[str]] = {}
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
                states = [marker_state(req.marker, env, e) for e in [""] + sorted(dist.extras_requested)]
                if None in states and True not in states:
                    note = f"marker:{name}:{req.name}"
                    if name in base_names:
                        undetermined.append(note)
                    else:
                        violate("MARKER_UNDETERMINABLE", name, f"marker of {req} needs a target field that was not observed")
                    continue
                if True not in states:
                    continue
            dep = canon(req.name)
            graph.setdefault(name, set()).add(dep)
            edge = (name, dep, str(req))
            first = edge not in seen_edges
            seen_edges.add(edge)
            if dep not in final:
                if first:
                    violate("MISSING_DEPENDENCY", dep, f"{name} requires {req}", _chain(parent, name) + [dep])
                continue
            satisfied = req.specifier.contains(final[dep].version, prereleases=True)
            if first and not satisfied and name in base_names and dep in base_names and not dist.extras_requested:
                preexisting.append({"package": dep, "requirer": name,
                                    "detail": f"{name} requires {req}, baseline has {final[dep].version}"})
            elif first and not satisfied:
                violate("UNSATISFIED_REQUIREMENT", dep, f"{name} requires {req}, plan keeps {final[dep].version}",
                        _chain(parent, name) + [dep])
            new_extras = {e.lower() for e in req.extras} - final[dep].extras_requested
            if new_extras:
                final[dep].extras_requested |= new_extras
                check_extras(dep, new_extras)
                if dep not in queued:
                    queue.append(dep)
                    queued.add(dep)
            parent.setdefault(dep, name)

    # a pre-existing conflict inside the requested profile's own closure invalidates the profile; elsewhere it is only recorded
    closure, todo = set(), deque(r for r in roots if r in final)
    while todo:
        n = todo.popleft()
        if n not in closure:
            closure.add(n)
            todo.extend(graph.get(n, ()))
    for item in preexisting:
        if item["package"] in closure or item["requirer"] in closure:
            violate("PREEXISTING_CONFLICT", item["package"], item["detail"], [item["requirer"], item["package"]])

    unverified = sorted(set(unverified) | set(undetermined) | target_unknown)
    status = BLOCKED if violations else (UNVERIFIED if unverified else ACCEPT)
    digest = None
    if len(hashes) == len(additions) and not violations:
        import hashlib
        digest = hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()
    return Verdict(status, violations, unverified, additions, {}, preexisting, digest, sorted(env), nvidia_used)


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
        meta = entry["metadata"]
        digest = sha256_of(entry["download_info"])
        if not digest or not _SHA256.fullmatch(digest):
            raise ValueError(f"no valid sha256 for {meta.get('name')}")
        lines.append(f"{canon(meta['name'])}=={meta['version']} --hash=sha256:{digest}")
    return sorted(lines)


def verify_post_install(before: dict, after: dict, additions: list[dict]) -> dict:
    """Compare the environment after an install with the one the plan was made for.
    UNCHANGED: nothing differs. CLEAN: exactly the planned additions and no baseline change. DIRTY: anything else (never rolled back)."""
    a = {canon(d["name"]): d["version"] for d in before["distributions"]}
    b = {canon(d["name"]): d["version"] for d in after["distributions"]}
    planned = {canon(x["name"]): x["version"] for x in additions}
    changed = sorted(n for n in a if n in b and a[n] != b[n])
    removed = sorted(n for n in a if n not in b)
    added = {n: v for n, v in b.items() if n not in a}
    unplanned = sorted(n for n in added if planned.get(n) != added[n])
    missing = sorted(n for n in planned if n not in added)
    if a == b:
        status = "UNCHANGED"
    elif not (changed or removed or unplanned or missing):
        status = "CLEAN"
    else:
        status = "DIRTY"
    return {"status": status, "baseline_changed": changed, "baseline_removed": removed,
            "unplanned_additions": unplanned, "missing_planned": missing}
