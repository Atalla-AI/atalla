"""Upstream metadata scanner and drift detector.

Reads public metadata only (PyPI JSON API, the NVIDIA simple index, GitHub releases). Nothing is installed or executed to discover metadata.
Network access goes through one injectable `fetch`, with an https host allowlist, a size cap, a timeout, a request budget and
conditional requests (ETag). "Upstream unavailable" is its own state and is never read as compatibility success.
Metadata findings never promote a GPU profile: they feed reports and deduplicated issues only.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import quote, urljoin, urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import InvalidSdistFilename, InvalidWheelFilename, parse_sdist_filename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .inventory import canon, requires_digest
from .policy import marker_environment, marker_state
from .sanitize import sanitize

SCAN_SCHEMA = "atalla.upstream-scan/1"
EVENTS_SCHEMA = "atalla.drift-events/1"
HOSTS = ("pypi.org", "files.pythonhosted.org", "pypi.nvidia.com", "api.github.com")
MAX_BYTES = 8 * 1024 * 1024
SIMPLE_MAX_BYTES = 32 * 1024 * 1024   # the Simple index of a project with thousands of wheels (pydantic-core) exceeds 8 MiB; still a hard cap
SIMPLE_ACCEPT = "application/vnd.pypi.simple.v1+json"
OBSERVED_STATES = ("OBSERVED", "PARTIAL_METADATA", "STALE_CACHED")
# states that mean "a public index has no usable answer for this name"; only the first is a monitoring problem
QUIET_STATES = ("PLATFORM_MANAGED", "PRIVATE_OR_LOCAL", "PUBLIC_UNAVAILABLE_ORIGIN_UNKNOWN")
TIMEOUT_S = 20

CRITICAL = ("marimo", "duckdb", "polars", "polars-runtime-32", "pyarrow", "numpy", "pandas", "torch", "jax", "jaxlib", "numba", "llvmlite",
             "cuda-python", "cuda-bindings", "cuda-core", "cuda-pathfinder", "cuda-toolkit", "nvidia-nvjitlink", "nvidia-cuda-runtime",
             "nvidia-cuda-nvrtc", "nvidia-cuda-nvcc", "nvidia-cublas", "nvidia-cudnn-cu13", "nvidia-nccl-cu13", "cupy-cuda13x", "cudf-cu13",
             "cudf-polars-cu13", "dask-cudf-cu13", "rmm-cu13", "cuml-cu13", "cugraph-cu13", "cuvs-cu13", "libcuvs-cu13", "pylibraft-cu13",
             "libraft-cu13", "librmm-cu13", "raft-dask-cu13", "rapids-logger", "pydantic", "sqlglot", "typer", "pyyaml", "pip", "packaging")
GITHUB_SOURCES = {"cupy-cuda13x": "cupy/cupy", "rmm-cu13": "rapidsai/rmm", "cudf-cu13": "rapidsai/cudf", "cuml-cu13": "rapidsai/cuml",
                  "cugraph-cu13": "rapidsai/cugraph", "cuvs-cu13": "rapidsai/cuvs", "marimo": "marimo-team/marimo", "duckdb": "duckdb/duckdb-python"}
NVIDIA_PACKAGES = ("cudf-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "rmm-cu13", "cuml-cu13", "cugraph-cu13", "cuvs-cu13", "libcuvs-cu13",
                   "librmm-cu13", "libraft-cu13", "pylibraft-cu13", "nvidia-nvjitlink", "nvidia-cuda-runtime")


class Unavailable(Exception):
    """Upstream could not be read; carries a sanitised reason."""

    def __init__(self, reason: str, code: str | None = None):
        super().__init__(reason)
        self.code = code or reason


def default_fetch(url: str, headers: dict, timeout: int = TIMEOUT_S, max_bytes: int = MAX_BYTES):
    """Returns (status, response_headers, body bytes). Redirects are followed only to allowlisted https hosts."""
    def allowed(u):
        parts = urlsplit(u)
        return parts.scheme == "https" and parts.hostname in HOSTS and parts.username is None

    class Guard(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            if not allowed(newurl):
                raise urllib.error.URLError("redirect to a non-allowlisted host")
            return super().redirect_request(req, fp, code, msg, hdrs, newurl)
    if not allowed(url):
        raise Unavailable("host not allowlisted")
    request = urllib.request.Request(url, headers={"User-Agent": "atalla-compat-scanner", **headers})  # noqa: S310 - https allowlist above
    opener = urllib.request.build_opener(Guard)
    try:
        with opener.open(request, timeout=timeout) as response:  # noqa: S310
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise Unavailable("response too large", "TOO_LARGE")
            return response.status, dict(response.headers), body
    except urllib.error.HTTPError as error:
        if error.code == 304:
            return 304, dict(error.headers), b""
        return error.code, dict(error.headers), b""
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise Unavailable(sanitize(type(error).__name__)) from error


class Budget:
    def __init__(self, limit: int):
        self.limit, self.used = limit, 0

    def take(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


class Client:
    """Cached, budgeted, conditional GET. `cache` maps url -> {etag, body_sha256, text}; persisted by the caller."""
    def __init__(self, fetch=default_fetch, cache: dict | None = None, budget: Budget | None = None, token: str | None = None):
        self.fetch, self.cache, self.budget, self.token = fetch, {} if cache is None else cache, budget or Budget(1500), token
        self.stats = {"requests": 0, "not_modified": 0, "cache_hits": 0, "stale_served": 0}
        self.stale: set[str] = set()   # urls answered from an older cached body because upstream failed

    def get(self, url: str, *, accept: str = "application/json", max_bytes: int = MAX_BYTES, reduce=None) -> bytes:
        headers = {"Accept": accept}
        cached = self.cache.get(url)
        if cached and cached.get("etag"):
            headers["If-None-Match"] = cached["etag"]
        if self.token and urlsplit(url).hostname == "api.github.com":
            headers["Authorization"] = f"Bearer {self.token}"  # only ever sent to the GitHub API
        if not self.budget.take():
            raise Unavailable("BUDGET_EXHAUSTED", "BUDGET")
        self.stats["requests"] += 1
        try:
            status, response_headers, body = self.fetch(url, headers, TIMEOUT_S, max_bytes)
        except Unavailable as error:
            if cached and error.code != "TOO_LARGE":
                return self._stale(url, cached)
            raise
        if status == 304 and cached:
            self.stats["not_modified"] += 1
            return cached["text"].encode()
        if status == 404:
            raise Unavailable("NOT_FOUND", "NOT_FOUND")
        if status != 200:
            if cached and (status == 429 or status >= 500):
                return self._stale(url, cached)
            raise Unavailable(f"HTTP {status}", "HTTP")
        etag = {k.lower(): v for k, v in response_headers.items()}.get("etag")
        # `reduce` keeps a compact derived body in the cache (the full Simple index carries URLs we never use)
        kept = reduce(body) if reduce else body
        self.cache[url] = {"etag": etag, "text": kept.decode("utf-8", "replace")}
        return kept

    def _stale(self, url: str, cached: dict) -> bytes:
        self.stats["stale_served"] += 1
        self.stale.add(url)
        return cached["text"].encode()


def _cuda_suffix(name: str, requires: list[str] | None) -> str | None:
    m = re.search(r"-cu(\d+)(?:x)?$|-cuda(\d+)x$", name)
    return (m.group(1) or m.group(2)) if m else None


def _tags(filename: str) -> list[str]:
    try:
        return sorted(f"{t.interpreter}-{t.abi}-{t.platform}" for t in parse_wheel_filename(filename)[3])
    except InvalidWheelFilename:
        return []


def observe_release(name: str, version: str, version_json: dict, release_files: list[dict]) -> dict:
    info = version_json.get("info", {})
    requires = info.get("requires_dist")
    wheels = [{"filename": f["filename"], "tags": _tags(f["filename"]), "sha256": f.get("digests", {}).get("sha256"),
               "uploaded": f.get("upload_time_iso_8601"), "yanked": bool(f.get("yanked"))}
              for f in release_files if f.get("packagetype") == "bdist_wheel"]
    return {"version": version, "released": min((w["uploaded"] for w in wheels if w["uploaded"]), default=None),
            "yanked": bool(release_files) and all(f.get("yanked") for f in release_files),
            "requires_python": info.get("requires_python"),
            # PyPI reports null when a release declares nothing; an absent key means this API did not carry the field
            "requires_dist": sorted(requires) if isinstance(requires, list) else ([] if "requires_dist" in info and requires is None else None),
            "requires_digest": requires_digest(sorted(requires) if isinstance(requires, list) else None),
            "provides_extra": sorted(info.get("provides_extra") or []) if "provides_extra" in info else None,
            "wheels": sorted(wheels, key=lambda w: w["filename"]), "cuda_suffix": _cuda_suffix(name, requires)}


def stable_versions(releases: dict) -> list[str]:
    out = []
    for v in releases:
        try:
            parsed = Version(v)
        except InvalidVersion:
            continue
        if not parsed.is_prerelease and not parsed.is_devrelease:
            out.append(v)
    return sorted(out, key=Version)


def _reduce_simple(body: bytes) -> bytes:
    data = json.loads(body)
    files = [{"filename": f.get("filename"), "hashes": {"sha256": (f.get("hashes") or {}).get("sha256")}, "yanked": f.get("yanked", False),
              "upload-time": f.get("upload-time"), "requires-python": f.get("requires-python")} for f in data.get("files", [])]
    return json.dumps({"versions": data.get("versions"), "files": files}, separators=(",", ":")).encode()


def _simple_index(client: Client, name: str) -> tuple[list[str], dict[str, list[dict]]]:
    """Versions and per-version files from the PEP 691/700 Simple JSON API: filenames, hashes, yanked flags. No per-release metadata."""
    data = json.loads(client.get(f"https://pypi.org/simple/{quote(canon(name))}/", accept=SIMPLE_ACCEPT, max_bytes=SIMPLE_MAX_BYTES, reduce=_reduce_simple))
    files: dict[str, list[dict]] = {}
    for f in data.get("files", []):
        filename = f.get("filename", "")
        version = None
        try:
            version = str(parse_wheel_filename(filename)[1]) if filename.endswith(".whl") else str(parse_sdist_filename(filename)[1])
        except (InvalidWheelFilename, InvalidSdistFilename):
            continue
        files.setdefault(version, []).append({"filename": filename, "packagetype": "bdist_wheel" if filename.endswith(".whl") else "sdist",
                                              "digests": {"sha256": (f.get("hashes") or {}).get("sha256")}, "yanked": bool(f.get("yanked")),
                                              "upload_time_iso_8601": f.get("upload-time"), "requires_python": f.get("requires-python")})
    versions = data.get("versions") or sorted(files)
    return list(versions), files


def classify_origin(record: dict | None, platform_managed: frozenset[str] = frozenset(), name: str = "", version: str | None = None) -> str:
    """Where a distribution came from, only from what was OBSERVED about it (installer, direct_url) or an explicit operator declaration.
    'public' means pip installed it from an index; it does not mean the name exists on PyPI."""
    if canon(name) in platform_managed:
        return "platform-managed"
    try:
        if version and Version(version).local:
            return "private-or-local"      # a local version label ("+sm120patch1", "+gabc123") cannot be uploaded to a public index
    except InvalidVersion:
        pass
    scheme = (record or {}).get("direct_url_scheme")
    if scheme:
        return "private-or-local"          # installed from a file, VCS or URL: there is no index record to compare
    if (record or {}).get("installer") in ("pip", "uv"):
        return "public"
    return "unknown"


def _quiet(name: str, baseline_version: str | None, origin: str, reason: str) -> dict:
    state = {"platform-managed": "PLATFORM_MANAGED", "private-or-local": "PRIVATE_OR_LOCAL"}.get(origin, "PUBLIC_UNAVAILABLE_ORIGIN_UNKNOWN")
    return {"name": canon(name), "baseline_version": baseline_version, "state": state, "origin": origin, "reason": reason,
            "note": "a public-index 404 says nothing about compatibility of a distribution that was not installed from that index"}


def scan_package(client: Client, name: str, baseline_version: str | None, *, keep_latest: int = 2, origin: str = "unknown") -> dict:
    """Observe the baseline version and the newest stable releases without ever fetching the project-level JSON (it carries every historical file and
    exceeds any sensible cap for projects like regex, grpcio, pydantic-core and aiohttp). Requests per package: 1 Simple index + at most keep_latest + 1
    exact-version documents, each under the response cap."""
    canonical = canon(name)
    base = {"name": canonical, "baseline_version": baseline_version, "origin": origin}
    index_url = f"https://pypi.org/simple/{quote(canonical)}/"
    partial_reason = None
    versions: list[str] = []
    files: dict[str, list[dict]] = {}
    try:
        versions, files = _simple_index(client, canonical)
    except Unavailable as error:
        if error.code == "NOT_FOUND":
            if origin in ("platform-managed", "private-or-local", "unknown"):
                return _quiet(name, baseline_version, origin, "NOT_FOUND on the public index")
            return base | {"state": "UPSTREAM_UNAVAILABLE", "reason": "NOT_FOUND"}   # installed from the index but not listed: a real finding
        if error.code == "BUDGET":
            return base | {"state": "BUDGET_EXHAUSTED", "reason": "request budget exhausted"}
        if error.code == "TOO_LARGE" and baseline_version:
            partial_reason = "the version index exceeded the response cap; only the baseline version was observed"
        else:
            return base | {"state": "UPSTREAM_UNAVAILABLE", "reason": str(error)}
    except json.JSONDecodeError:
        return base | {"state": "UPSTREAM_UNAVAILABLE", "reason": "malformed JSON"}
    stable = stable_versions({v: None for v in versions})
    wanted = stable[-keep_latest:]
    known_baseline = bool(baseline_version and baseline_version in versions)
    if baseline_version and (known_baseline or partial_reason) and baseline_version not in wanted:
        wanted = [baseline_version] + wanted
    observed, errors = [], {}
    for version in wanted:
        try:
            vjson = json.loads(client.get(f"https://pypi.org/pypi/{quote(canonical)}/{quote(version)}/json"))
        except (Unavailable, json.JSONDecodeError) as error:
            errors[version] = sanitize(str(error), 120)
            continue
        observed.append(observe_release(canonical, version, vjson, files.get(version) or vjson.get("urls", [])))
    if not observed:
        return base | {"state": "BUDGET_EXHAUSTED" if any("BUDGET" in e for e in errors.values()) else "UPSTREAM_UNAVAILABLE",
                       "reason": partial_reason or "no release could be read", "errors": errors}
    stale = any(u in client.stale for u in [index_url] + [f"https://pypi.org/pypi/{quote(canonical)}/{quote(v)}/json" for v in wanted])
    state = "PARTIAL_METADATA" if (partial_reason or errors) else ("STALE_CACHED" if stale else "OBSERVED")
    result = base | {"state": state, "latest_stable": stable[-1] if stable else (wanted[-1] if wanted else None),
                     "baseline_published": known_baseline if versions else None, "releases": observed, "errors": errors,
                     "source": {"index": "pypi.org", "url": index_url, "strategy": "simple-index + exact-version"}}
    if partial_reason:
        result["partial_reason"] = partial_reason
    if stale:
        result["stale"] = True
    return result


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            d = dict(attrs)
            if d.get("href"):
                self.files.append((d["href"], d))


def scan_nvidia_index(client: Client, name: str) -> dict:
    """File names, wheel tags and hashes from the official NVIDIA simple index. Requires-Dist is not on this index: recorded as unknown."""
    base = f"https://pypi.nvidia.com/{quote(canon(name))}/"
    try:
        parser = _Links()
        parser.feed(client.get(base, accept="text/html").decode("utf-8", "replace"))
    except Unavailable as error:
        return {"name": canon(name), "state": "UPSTREAM_UNAVAILABLE", "reason": str(error), "index": "pypi.nvidia.com"}
    files = []
    for href, attrs in parser.files:
        target = urljoin(base, href)
        if urlsplit(target).hostname not in ("pypi.nvidia.com", "files.pythonhosted.org"):
            continue  # cross-host links are ignored, never followed
        filename = urlsplit(target).path.rsplit("/", 1)[-1]
        sha = re.search(r"sha256=([0-9a-f]{64})", urlsplit(target).fragment)
        if filename.endswith(".whl"):
            files.append({"filename": filename, "tags": _tags(filename), "sha256": sha.group(1) if sha else None,
                          "yanked": "data-yanked" in attrs, "requires_python": attrs.get("data-requires-python")})
    return {"name": canon(name), "state": "OBSERVED", "index": "pypi.nvidia.com", "wheels": sorted(files, key=lambda f: f["filename"]),
            "requires_dist": None, "note": "Requires-Dist is not published on the simple index: unknown"}


def scan_github(client: Client, repo: str) -> dict:
    try:
        data = json.loads(client.get(f"https://api.github.com/repos/{repo}/releases?per_page=5", accept="application/vnd.github+json"))
    except (Unavailable, json.JSONDecodeError) as error:
        return {"repo": repo, "state": "UPSTREAM_UNAVAILABLE", "reason": sanitize(str(error), 120)}
    return {"repo": repo, "state": "OBSERVED", "releases": [{"tag": r.get("tag_name"), "published": r.get("published_at"),
                                                            "prerelease": bool(r.get("prerelease")), "draft": bool(r.get("draft"))}
                                                           for r in data if isinstance(r, dict)]}


def select_names(snapshot: dict, scope: str) -> list[str]:
    names = sorted({canon(d["name"]) for d in snapshot["distributions"]})
    if scope == "full":
        return sorted(set(names) | {n for n in CRITICAL})
    return [n for n in CRITICAL if n in names or n.startswith(("cu", "rmm", "libcu", "pylib", "nvidia", "atalla"))]


def scan(snapshot: dict, *, scope: str, client: Client, nvidia: bool = True, github: bool = True, now: datetime | None = None,
         platform_managed: frozenset[str] | set[str] = frozenset()) -> dict:
    platform_managed = frozenset(canon(n) for n in platform_managed)
    records = {canon(d["name"]): d for d in snapshot["distributions"]}
    base_versions = {canon(d["name"]): d["version"] for d in snapshot["distributions"]}
    names = select_names(snapshot, scope)
    result = {"schema": SCAN_SCHEMA, "generated": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"), "scope": scope,
              "baseline_fingerprint": snapshot.get("fingerprint"), "packages": {}, "nvidia": {}, "github": {}}
    for name in names:
        result["packages"][name] = scan_package(client, name, base_versions.get(name),
                                                 origin=classify_origin(records.get(name), platform_managed, name, base_versions.get(name)))
        if client.budget.used >= client.budget.limit:
            break
    unscanned = [n for n in names if n not in result["packages"] or result["packages"][n]["state"] == "BUDGET_EXHAUSTED"]
    if nvidia and scope in ("critical", "full"):
        for name in NVIDIA_PACKAGES:
            if client.budget.used >= client.budget.limit:
                break
            result["nvidia"][name] = scan_nvidia_index(client, name)
    if github:
        for name, repo in GITHUB_SOURCES.items():
            if client.budget.used >= client.budget.limit:
                break
            result["github"][repo] = scan_github(client, repo)
    result["coverage"] = {"selected": len(names), "scanned": len(result["packages"]), "unscanned_budget": unscanned,
                          "requests": client.stats["requests"], "not_modified": client.stats["not_modified"], "budget": client.budget.limit}
    result["complete"] = not unscanned
    return result


# ---- drift ---------------------------------------------------------------------------------------------------------
def _edges(requires):
    out = set()
    for line in requires or []:
        try:
            out.add(canon(Requirement(line).name))
        except InvalidRequirement:
            continue
    return out


# kinds whose detail text changes between scans (an age in days, a count, a transient reason) while the finding stays the same: identity is kind + package
VOLATILE = ("STALE_OBSERVATION", "STALE_SCAN", "SCAN_INCOMPLETE", "STALE_CACHED_OBSERVATION", "UPSTREAM_UNAVAILABLE", "PARTIAL_METADATA")


def event(kind: str, package: str, detail: str, version: str | None = None, severity: str = "info") -> dict:
    cause = "" if kind in VOLATILE else detail
    fp = hashlib.sha256(f"{kind}|{package}|{version}|{cause}".encode()).hexdigest()[:20]
    return {"kind": kind, "package": package, "version": version, "detail": detail, "severity": severity, "fingerprint": fp}


def compare(previous: dict | None, current: dict, snapshot: dict, *, now: datetime | None = None, stale_days: int = 10) -> dict:
    """Events between two scans and against the observed snapshot. Metadata findings only; nothing here promotes a profile."""
    now = now or datetime.now(timezone.utc)
    events = []
    base = {canon(d["name"]): d["version"] for d in snapshot["distributions"]}
    generated = datetime.strptime(current["generated"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    snap_time = snapshot.get("captured")
    if snap_time:
        age = (now - datetime.strptime(snap_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).days
        if age > stale_days:
            events.append(event("STALE_OBSERVATION", "environment", f"snapshot is {age} days old; molab may have changed", severity="warn"))
    if (now - generated).days > stale_days:
        events.append(event("STALE_SCAN", "scanner", f"scan is {(now - generated).days} days old", severity="warn"))
    if not current.get("complete", True):
        events.append(event("SCAN_INCOMPLETE", "scanner", f"{len(current['coverage']['unscanned_budget'])} package(s) not scanned (request budget)", severity="warn"))
    prev_pkgs = (previous or {}).get("packages", {})
    for name, now_p in sorted(current["packages"].items()):
        state = now_p["state"]
        if state in QUIET_STATES:
            events.append(event("ORIGIN_NOT_PUBLIC" if state != "PUBLIC_UNAVAILABLE_ORIGIN_UNKNOWN" else "PUBLIC_UNAVAILABLE_ORIGIN_UNKNOWN", name,
                                f"{state}: {now_p.get('reason', '')}; no public-index comparison is possible", severity="info"))
            continue
        if state == "BUDGET_EXHAUSTED":
            continue   # already reported once as SCAN_INCOMPLETE; a per-package duplicate would be noise
        if state not in OBSERVED_STATES:
            events.append(event("UPSTREAM_UNAVAILABLE", name, now_p.get("reason", "unknown"), severity="warn"))
            continue
        if state == "PARTIAL_METADATA":
            events.append(event("PARTIAL_METADATA", name, now_p.get("partial_reason") or f"{len(now_p.get('errors', {}))} release document(s) unreadable", severity="info"))
        if state == "STALE_CACHED":
            events.append(event("STALE_CACHED_OBSERVATION", name, "answered from an older cached response because upstream failed", severity="info"))
        old_p = prev_pkgs.get(name)
        old_rel = {r["version"]: r for r in (old_p or {}).get("releases", [])}
        for rel in now_p["releases"]:
            v = rel["version"]
            if rel["yanked"]:
                events.append(event("YANKED", name, f"{v} is yanked upstream", v, "warn" if base.get(name) == v else "info"))
            before = old_rel.get(v)
            if before and before["requires_digest"] != rel["requires_digest"]:
                added = sorted(_edges(rel["requires_dist"]) - _edges(before["requires_dist"]))
                removed = sorted(_edges(before["requires_dist"]) - _edges(rel["requires_dist"]))
                events.append(event("DEPENDENCY_EDGE_DRIFT", name, f"Requires-Dist changed at the same version {v}: +{added} -{removed}", v, "warn"))
            if before and sorted(w["filename"] for w in before["wheels"]) != sorted(w["filename"] for w in rel["wheels"]):
                events.append(event("WHEELS_CHANGED", name, f"wheel set changed at {v}", v))
            if before and before["requires_python"] != rel["requires_python"]:
                events.append(event("REQUIRES_PYTHON_CHANGED", name, f"{before['requires_python']} -> {rel['requires_python']}", v, "warn"))
            if old_p and v not in old_rel and Version(v) > Version(old_p.get("latest_stable") or "0"):
                events.append(event("NEW_RELEASE", name, f"new stable release {v} (released {rel['released']})", v))
        if old_p and old_p["state"] in OBSERVED_STATES and now_p["baseline_version"] and now_p.get("baseline_published") is False and now_p.get("origin") not in ("private-or-local", "platform-managed"):
            events.append(event("BASELINE_VERSION_REMOVED", name, f"baseline {now_p['baseline_version']} no longer listed upstream", severity="warn"))
        for rel in now_p["releases"]:
            if rel["version"] != now_p["baseline_version"]:
                continue
            for dep in sorted(_edges(rel["requires_dist"])):
                if old_rel.get(rel["version"]) is not None and dep not in _edges(old_rel[rel["version"]]["requires_dist"]):
                    events.append(event("NEW_TRANSITIVE_PACKAGE", dep, f"{name} {rel['version']} now requires {dep}", rel["version"], "warn"))
    for name in sorted(set(prev_pkgs) - set(current["packages"])):
        if current.get("complete", True):
            events.append(event("PACKAGE_REMOVED_FROM_SCOPE", name, "no longer scanned", severity="info"))
    return {"schema": EVENTS_SCHEMA, "generated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "events": sorted(events, key=lambda e: e["fingerprint"])}


def static_candidate_check(scan_package_result: dict, snapshot: dict) -> list[dict]:
    """Metadata-only: do the *direct* requirements of each newest release hold against the baseline? Never a compatibility proof."""
    env = marker_environment(snapshot)
    base = {canon(d["name"]): d["version"] for d in snapshot["distributions"]}
    out = []
    for rel in scan_package_result.get("releases", []):
        problems, unknown = [], rel["requires_dist"] is None
        for line in rel["requires_dist"] or []:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                problems.append(f"unparsable {line!r}")
                continue
            if req.marker is not None and marker_state(req.marker, env, "") is not True:
                continue
            have = base.get(canon(req.name))
            if have is not None and not req.specifier.contains(have, prereleases=True):
                problems.append(f"{req} vs baseline {have}")
        out.append({"package": scan_package_result["name"], "version": rel["version"],
                    "direct_status": "UNKNOWN" if unknown else ("CONFLICT" if problems else "NO_DIRECT_CONFLICT"), "conflicts": problems,
                    "note": "metadata only; transitive resolution, hardware and runtime are not evaluated"})
    return out


def issue_fingerprint(issue: dict) -> str | None:
    """The identity of an already filed automated issue. For volatile kinds it comes from the title, so markers written by older releases
    (which hashed the detail text) still match; for version-bound findings the marker in the body is the identity."""
    title, marker = _TITLE.match(issue.get("title") or ""), _FP.search(issue.get("body") or "")
    if title and title.group(1) in VOLATILE:
        return event(title.group(1), title.group(2), "")["fingerprint"]
    return marker.group(1) if marker else None


def _filed(existing) -> set[str]:
    """Fingerprints that suppress a new issue. ``existing`` holds fingerprint strings and/or issue records {title, body, state}.
    A closed issue of a volatile kind does not suppress: the finding came back and is worth filing again."""
    known = set()
    for item in existing:
        if isinstance(item, str):
            known.add(item)
            continue
        title = _TITLE.match(item.get("title") or "")
        closed = str(item.get("state", "")).upper() == "CLOSED"
        fp = issue_fingerprint(item)
        if fp and not (closed and title and title.group(1) in VOLATILE):
            known.add(fp)
    return known


def issue_plan(events: list[dict], existing, *, max_new: int = 5) -> dict:
    """Deduplicated, bounded issue proposals: only warn-level events, skipping findings already filed."""
    known = _filed(existing)
    warn = {e["fingerprint"]: e for e in events if e["severity"] == "warn"}
    candidates = [e for fp, e in warn.items() if fp not in known]
    fresh = candidates[:max_new]
    return {"new": [{"title": f"[compat] {e['kind']}: {e['package']}",
                     "body": f"{e['detail']}\n\nMetadata observation only; no GPU profile is promoted or demoted by it.\n\n<!-- atalla-fp:{e['fingerprint']} -->",
                     "labels": ["compatibility", "automated"], "fingerprint": e["fingerprint"]} for e in fresh],
            "suppressed_duplicates": len(warn) - len(candidates),
            "deferred_over_budget": max(0, len(candidates) - max_new)}


_FP = re.compile(r"atalla-fp:([0-9a-f]{20})")
_TITLE = re.compile(r"^\[compat\] ([A-Z_]+): (.+)$")
# kinds whose cause can be re-checked from a scan alone; anything else needs a person
RECOVERABLE = ("UPSTREAM_UNAVAILABLE", "BASELINE_VERSION_REMOVED", "PARTIAL_METADATA", "STALE_CACHED_OBSERVATION", "SCAN_INCOMPLETE",
               "STALE_OBSERVATION", "STALE_SCAN")
_NOT_A_PACKAGE = ("environment", "scanner")   # findings about the scan itself: a complete scan that no longer emits them has re-checked them


def recovery_plan(open_issues: list[dict], events: list[dict], scan_result: dict) -> dict:
    """Which open automated issues are resolved by the CURRENT scan, with the evidence. Close only when: the fingerprint is no longer emitted AND the
    package was actually read this time (observed, or classified as a non-public origin). A package that was not scanned (budget) keeps its issue.
    ``duplicates`` are later issues filed for a finding that an earlier open issue already tracks.
    Nothing here closes anything; the caller applies `close`/`duplicates` and writes the reason into the issue."""
    live = {e["fingerprint"] for e in events}
    close, keep, duplicates, canonical = [], [], [], {}
    for issue in sorted(open_issues, key=lambda i: i.get("number") or 0):
        match, title = _FP.search(issue.get("body") or ""), _TITLE.match(issue.get("title") or "")
        if not match or not title:
            keep.append({"number": issue.get("number"), "why": "not an automated compatibility issue (no fingerprint/title)"})
            continue
        fp, kind, package = issue_fingerprint(issue), title.group(1), title.group(2)
        entry = scan_result.get("packages", {}).get(package)
        if package in _NOT_A_PACKAGE and scan_result.get("complete", True):
            entry = {"state": "OBSERVED"}
        first = canonical.setdefault(fp, issue.get("number"))
        if fp in live and first != issue.get("number"):
            duplicates.append({"number": issue.get("number"), "canonical": first, "fingerprint": fp})
        elif fp in live:
            keep.append({"number": issue.get("number"), "why": "the same finding is still present"})
        elif kind not in RECOVERABLE:
            keep.append({"number": issue.get("number"), "why": f"{kind} needs a person to review"})
        elif entry is None or entry["state"] in ("BUDGET_EXHAUSTED", "UPSTREAM_UNAVAILABLE"):
            keep.append({"number": issue.get("number"), "why": "the package was not successfully read in the current scan"})
        else:
            close.append({"number": issue.get("number"), "fingerprint": fp, "package": package,
                          "evidence": f"current scan state {entry['state']}" + (f" ({entry.get('origin')})" if entry.get("origin") else ""),
                          "scan_generated": scan_result.get("generated")})
    return {"close": close, "keep": keep, "duplicates": duplicates}
