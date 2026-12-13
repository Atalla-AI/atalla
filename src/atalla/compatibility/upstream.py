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
from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .inventory import canon, requires_digest
from .policy import marker_environment, marker_state
from .sanitize import sanitize

SCAN_SCHEMA = "atalla.upstream-scan/1"
EVENTS_SCHEMA = "atalla.drift-events/1"
HOSTS = ("pypi.org", "files.pythonhosted.org", "pypi.nvidia.com", "api.github.com")
MAX_BYTES = 8 * 1024 * 1024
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
                raise Unavailable("response too large")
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
        self.stats = {"requests": 0, "not_modified": 0, "cache_hits": 0}

    def get(self, url: str, *, accept: str = "application/json") -> bytes:
        headers = {"Accept": accept}
        cached = self.cache.get(url)
        if cached and cached.get("etag"):
            headers["If-None-Match"] = cached["etag"]
        if self.token and urlsplit(url).hostname == "api.github.com":
            headers["Authorization"] = f"Bearer {self.token}"  # only ever sent to the GitHub API
        if not self.budget.take():
            raise Unavailable("BUDGET_EXHAUSTED")
        self.stats["requests"] += 1
        status, response_headers, body = self.fetch(url, headers)
        if status == 304 and cached:
            self.stats["not_modified"] += 1
            return cached["text"].encode()
        if status == 404:
            raise Unavailable("NOT_FOUND")
        if status != 200:
            raise Unavailable(f"HTTP {status}")
        etag = {k.lower(): v for k, v in response_headers.items()}.get("etag")
        self.cache[url] = {"etag": etag, "text": body.decode("utf-8", "replace")}
        return body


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


def scan_package(client: Client, name: str, baseline_version: str | None, *, keep_latest: int = 2) -> dict:
    """Observe the baseline version and the newest stable releases (bounded: at most keep_latest + 2 requests per package)."""
    url = f"https://pypi.org/pypi/{quote(canon(name))}/json"
    try:
        project = json.loads(client.get(url))
    except Unavailable as error:
        return {"name": canon(name), "baseline_version": baseline_version, "state": "UPSTREAM_UNAVAILABLE", "reason": str(error)}
    except json.JSONDecodeError:
        return {"name": canon(name), "baseline_version": baseline_version, "state": "UPSTREAM_UNAVAILABLE", "reason": "malformed JSON"}
    releases = project.get("releases", {})
    wanted = stable_versions(releases)[-keep_latest:]
    if baseline_version and baseline_version in releases and baseline_version not in wanted:
        wanted = [baseline_version] + wanted
    observed, errors = [], {}
    for version in wanted:
        try:
            vjson = json.loads(client.get(f"https://pypi.org/pypi/{quote(canon(name))}/{quote(version)}/json"))
        except (Unavailable, json.JSONDecodeError) as error:
            errors[version] = sanitize(str(error), 120)
            continue
        observed.append(observe_release(canon(name), version, vjson, releases.get(version, [])))
    return {"name": canon(name), "baseline_version": baseline_version, "state": "OBSERVED" if observed else "UPSTREAM_UNAVAILABLE",
            "latest_stable": wanted[-1] if wanted else None, "baseline_published": bool(baseline_version and baseline_version in releases),
            "releases": observed, "errors": errors, "source": {"index": "pypi.org", "url": url}}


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


def scan(snapshot: dict, *, scope: str, client: Client, nvidia: bool = True, github: bool = True, now: datetime | None = None) -> dict:
    base_versions = {canon(d["name"]): d["version"] for d in snapshot["distributions"]}
    names = select_names(snapshot, scope)
    result = {"schema": SCAN_SCHEMA, "generated": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"), "scope": scope,
              "baseline_fingerprint": snapshot.get("fingerprint"), "packages": {}, "nvidia": {}, "github": {}}
    for name in names:
        result["packages"][name] = scan_package(client, name, base_versions.get(name))
        if client.budget.used >= client.budget.limit:
            break
    unscanned = [n for n in names if n not in result["packages"]]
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


def event(kind: str, package: str, detail: str, version: str | None = None, severity: str = "info") -> dict:
    fp = hashlib.sha256(f"{kind}|{package}|{version}|{detail}".encode()).hexdigest()[:20]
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
        if now_p["state"] != "OBSERVED":
            events.append(event("UPSTREAM_UNAVAILABLE", name, now_p.get("reason", "unknown"), severity="warn"))
            continue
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
        if old_p and old_p["state"] == "OBSERVED" and now_p["baseline_version"] and not now_p.get("baseline_published", True):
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


def issue_plan(events: list[dict], existing_fingerprints: set[str], *, max_new: int = 5) -> dict:
    """Deduplicated, bounded issue proposals: only warn-level events, skipping fingerprints already filed."""
    candidates = [e for e in events if e["severity"] == "warn" and e["fingerprint"] not in existing_fingerprints]
    fresh = candidates[:max_new]
    return {"new": [{"title": f"[compat] {e['kind']}: {e['package']}",
                     "body": f"{e['detail']}\n\nMetadata observation only; no GPU profile is promoted or demoted by it.\n\n<!-- atalla-fp:{e['fingerprint']} -->",
                     "labels": ["compatibility", "automated"], "fingerprint": e["fingerprint"]} for e in fresh],
            "suppressed_duplicates": len([e for e in events if e["fingerprint"] in existing_fingerprints]),
            "deferred_over_budget": max(0, len(candidates) - max_new)}
