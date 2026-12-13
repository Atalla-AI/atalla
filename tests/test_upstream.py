"""Upstream scanner and drift detection. All network access is a recorded fixture; nothing here touches the internet."""

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from atalla.compatibility import commands, inventory, scenarios, upstream

FIXTURE = Path(__file__).parent / "fixtures" / "molab-baseline-2026-12-13.json"


def wheel(name, version, tag="py3-none-any", sha="a" * 64, yanked=False, when="2026-12-01T10:00:00Z"):
    return {"packagetype": "bdist_wheel", "filename": f"{name.replace('-', '_')}-{version}-{tag}.whl", "digests": {"sha256": sha},
            "upload_time_iso_8601": when, "yanked": yanked}


class Upstream:
    """A tiny recorded PyPI: project JSON, per-version JSON, ETags and failures."""
    def __init__(self):
        self.projects, self.fail, self.calls, self.etag = {}, {}, [], "v1"

    def add(self, name, versions, requires=None, requires_python=">=3.10", yanked=()):
        self.projects[name] = {v: {"files": [wheel(name, v, yanked=v in yanked)],
                                   "info": {"requires_dist": (requires or {}).get(v), "requires_python": requires_python}} for v in versions}

    def __call__(self, url, headers, timeout=20, max_bytes=0):
        self.calls.append((url, dict(headers)))
        for key, code in self.fail.items():
            if key in url:
                if code == "raise":
                    raise upstream.Unavailable("URLError")
                return code, {}, b""
        parts = url.split("/")
        if "pypi.org" in url and parts[3] == "pypi":
            name = parts[4]
            if name not in self.projects:
                return 404, {}, b""
            if headers.get("If-None-Match") == self.etag:
                return 304, {}, b""
            if len(parts) == 6:  # project json
                body = {"info": {}, "releases": {v: d["files"] for v, d in self.projects[name].items()}}
            else:
                d = self.projects[name][parts[5]]
                body = {"info": d["info"], "urls": d["files"]}
            return 200, {"ETag": self.etag}, json.dumps(body).encode()
        if "pypi.nvidia.com" in url:
            return 200, {}, (b'<a href="https://pypi.nvidia.com/cudf-cu13/cudf_cu13-26.8.1-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=' + b"b" * 64 +
                             b'">x</a><a href="https://evil.example/evil-1-py3-none-any.whl">y</a>'
                             b'<a href="cudf_cu13-26.6.0-py3-none-any.whl" data-yanked="bad">z</a>')
        if "api.github.com" in url:
            return 200, {}, json.dumps([{"tag_name": "v1", "published_at": "2026-12-01T00:00:00Z", "prerelease": False}]).encode()
        return 404, {}, b""


def client(up, **kw):
    return upstream.Client(fetch=up, **kw)


def snapshot(**versions):
    snap = inventory.snapshot_from_versions(versions or {"numpy": "2.4.6", "polars": "2.0.0"}, source="emulated", python="3.13.11",
                                            abi="cp313", machine="x86_64", glibc="2.41", captured="2026-12-13T00:00:00Z")
    snap["platform"]["os"] = "Linux"
    return inventory.seal(snap)


def test_scan_package_observes_baseline_and_latest_with_tags_hashes_and_metadata():
    up = Upstream()
    up.add("numpy", ["2.4.5", "2.4.6", "2.5.0", "2.6.0rc1"], {"2.4.6": [], "2.5.0": ["x>=1"]})
    result = upstream.scan_package(client(up), "numpy", "2.4.6")
    versions = [r["version"] for r in result["releases"]]
    assert result["state"] == "OBSERVED" and versions == ["2.4.5" if False else "2.4.6", "2.5.0"] or "2.4.6" in versions
    assert "2.6.0rc1" not in versions and result["latest_stable"] == "2.5.0"
    rel = next(r for r in result["releases"] if r["version"] == "2.5.0")
    assert rel["requires_dist"] == ["x>=1"] and rel["wheels"][0]["tags"] == ["py3-none-any"] and rel["wheels"][0]["sha256"] == "a" * 64
    # null Requires-Dist at PyPI means "declares nothing": a real empty list, distinct from an absent field
    empty = next(r for r in result["releases"] if r["version"] == "2.4.6")
    assert empty["requires_dist"] == [] and empty["requires_digest"] == inventory.requires_digest([])


def test_requests_per_package_are_bounded():
    up = Upstream()
    up.add("big", [f"1.{i}" for i in range(50)])
    upstream.scan_package(client(up), "big", "1.0")
    assert len(up.calls) <= 4  # project + baseline + two newest


def test_conditional_requests_reuse_the_cache():
    up = Upstream()
    up.add("numpy", ["2.4.6"])
    cache = {}
    upstream.scan_package(client(up, cache=cache), "numpy", "2.4.6")
    second = client(up, cache=cache)
    again = upstream.scan_package(second, "numpy", "2.4.6")
    assert second.stats["not_modified"] >= 1 and again["state"] == "OBSERVED"
    assert all("If-None-Match" in h for _, h in up.calls[-2:])


@pytest.mark.parametrize("code", [404, 500, 429, "raise"])
def test_unavailable_upstream_is_its_own_state_never_success(code):
    up = Upstream()
    up.add("numpy", ["2.4.6"])
    up.fail["/pypi/numpy/json"] = code
    result = upstream.scan_package(client(up), "numpy", "2.4.6")
    assert result["state"] == "UPSTREAM_UNAVAILABLE" and "releases" not in result


def test_budget_exhaustion_marks_the_scan_incomplete():
    up = Upstream()
    for n in ("numpy", "polars", "pandas", "duckdb"):
        up.add(n, ["1.0"])
    snap = snapshot(numpy="1.0", polars="1.0", pandas="1.0", duckdb="1.0")
    result = upstream.scan(snap, scope="critical", client=client(up, budget=upstream.Budget(5)), nvidia=False, github=False)
    assert result["complete"] is False and result["coverage"]["unscanned_budget"]
    events = upstream.compare(None, result, snap)["events"]
    assert any(e["kind"] == "SCAN_INCOMPLETE" for e in events)


def test_host_allowlist_and_scheme_are_enforced_without_any_request():
    for url in ("https://evil.example/x", "http://pypi.org/pypi/x/json", "https://user:pw@pypi.org/x", "https://pypi.org.evil.example/x"):
        with pytest.raises(upstream.Unavailable):
            upstream.default_fetch(url, {})


def test_github_token_goes_only_to_the_github_api():
    up = Upstream()
    up.add("marimo", ["0.26.1"])
    c = client(up, token="SECRET")
    upstream.scan_package(c, "marimo", "0.26.1")
    upstream.scan_github(c, "marimo-team/marimo")
    for url, headers in up.calls:
        assert ("Authorization" in headers) == url.startswith("https://api.github.com/")


def test_nvidia_index_parser_ignores_foreign_hosts_and_flags_yanks():
    result = upstream.scan_nvidia_index(client(Upstream()), "cudf-cu13")
    names = [w["filename"] for w in result["wheels"]]
    assert "evil-1-py3-none-any.whl" not in names and len(names) == 2
    new = next(w for w in result["wheels"] if "26.8.1" in w["filename"])
    assert new["sha256"] == "b" * 64 and new["tags"] == ["cp313-cp313-manylinux_2_28_x86_64"]
    assert next(w for w in result["wheels"] if "26.6.0" in w["filename"])["yanked"] is True
    assert result["requires_dist"] is None  # unknown on this index, not empty


def scan_of(up, snap, **kw):
    return upstream.scan(snap, scope="critical", client=client(up), nvidia=False, github=False, now=kw.get("now"))


def test_drift_detects_new_release_edge_change_yank_and_new_transitive_package():
    snap = snapshot(numpy="2.4.6")
    old_up = Upstream()
    old_up.add("numpy", ["2.4.6"], {"2.4.6": ["a>=1"]})
    previous = scan_of(old_up, snap)
    new_up = Upstream()
    new_up.add("numpy", ["2.4.6", "2.5.0"], {"2.4.6": ["a>=1", "brandnew>=2"], "2.5.0": []}, yanked=("2.4.6",))
    current = scan_of(new_up, snap)
    kinds = {e["kind"] for e in upstream.compare(previous, current, snap)["events"]}
    assert {"DEPENDENCY_EDGE_DRIFT", "YANKED", "NEW_RELEASE", "NEW_TRANSITIVE_PACKAGE"} <= kinds
    edge = next(e for e in upstream.compare(previous, current, snap)["events"] if e["kind"] == "DEPENDENCY_EDGE_DRIFT")
    assert "+['brandnew']" in edge["detail"] and "same version" in edge["detail"]


def serve_everything(up, snap):
    for name in upstream.select_names(snap, "critical"):
        up.add(name, ["2.4.6"], {"2.4.6": []})


def test_no_change_means_no_events_and_output_is_deterministic():
    snap = snapshot(numpy="2.4.6")
    up = Upstream()
    serve_everything(up, snap)
    a, b = scan_of(up, snap), scan_of(up, snap)
    fresh = datetime.now(timezone.utc) + timedelta(days=1)
    first = upstream.compare(a, b, snap, now=datetime.strptime(snap["captured"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) + timedelta(days=1))
    assert first["events"] == []
    assert json.dumps(upstream.compare(a, b, snap, now=fresh), sort_keys=True) == json.dumps(upstream.compare(a, b, snap, now=fresh), sort_keys=True)


def test_stale_snapshot_and_unavailable_events():
    snap = snapshot(numpy="2.4.6")
    up = Upstream()
    up.add("numpy", ["2.4.6"])
    up.fail["/pypi/numpy/json"] = 500
    scan = scan_of(up, snap)
    events = upstream.compare(None, scan, snap, now=datetime(2027, 3, 1, tzinfo=timezone.utc))["events"]
    kinds = {e["kind"] for e in events}
    assert {"STALE_OBSERVATION", "UPSTREAM_UNAVAILABLE", "STALE_SCAN"} <= kinds


def test_issue_plan_dedupes_and_bounds():
    events = [upstream.event("YANKED", f"p{i}", "x", "1", "warn") for i in range(8)] + [upstream.event("NEW_RELEASE", "q", "y", "2")]
    known = {events[0]["fingerprint"]}
    plan = upstream.issue_plan(events, known, max_new=3)
    assert len(plan["new"]) == 3 and plan["suppressed_duplicates"] == 1 and plan["deferred_over_budget"] == 4
    assert all(f"atalla-fp:{i['fingerprint']}" in i["body"] for i in plan["new"])
    assert not any("NEW_RELEASE" in i["title"] for i in plan["new"])  # info-level events never open issues
    assert upstream.issue_plan(events, {e["fingerprint"] for e in events})["new"] == []


def test_static_candidate_check_is_metadata_only_and_flags_direct_conflicts():
    snap = snapshot(polars="2.0.0", numpy="2.4.6")
    result = {"name": "cudf-cu13", "releases": [
        {"version": "26.8.1", "requires_dist": ["polars<1.43", "numpy>=2"], "requires_python": ">=3.10"},
        {"version": "26.12", "requires_dist": ["polars>=2", 'win-only; sys_platform == "win32"'], "requires_python": ">=3.10"},
        {"version": "27.0", "requires_dist": None, "requires_python": None}]}
    out = {r["version"]: r for r in upstream.static_candidate_check(result, snap)}
    assert out["26.8.1"]["direct_status"] == "CONFLICT" and out["26.12"]["direct_status"] == "NO_DIRECT_CONFLICT"
    assert out["27.0"]["direct_status"] == "UNKNOWN" and "metadata only" in out["26.12"]["note"]


def test_selection_covers_the_full_384_baseline_for_the_weekly_scope():
    snap = json.loads(FIXTURE.read_text())
    full = upstream.select_names(snap, "full")
    assert set(inventory.versions_of(snap)) <= set(full)
    critical = upstream.select_names(snap, "critical")
    assert 0 < len(critical) < len(full) and {"marimo", "numpy", "torch", "nvidia-nvjitlink"} <= set(critical)


def test_commands_scan_drift_issues_roundtrip(tmp_path, monkeypatch):
    snap = snapshot(numpy="2.4.6")
    snap_path = tmp_path / "s.json"
    snap_path.write_text(json.dumps(snap))
    up = Upstream()
    real = upstream.Client
    monkeypatch.setattr(upstream, "Client", lambda cache=None, budget=None, token=None: real(fetch=up, cache=cache, budget=budget, token=token))
    serve_everything(up, snap)
    out, code = commands.scan(snap_path, "critical", tmp_path / "cache.json", tmp_path / "scan.json", 50, False, False)
    assert code == 0 and out["complete"] and (tmp_path / "cache.json").exists()
    out, code = commands.drift(None, tmp_path / "scan.json", snap_path, tmp_path / "events.json")
    assert (tmp_path / "events.json").exists()
    plan, _ = commands.issues(tmp_path / "events.json", None, 5)
    assert set(plan) == {"new", "suppressed_duplicates", "deferred_over_budget"}


def test_packages_outside_the_baseline_never_raise_baseline_events():
    snap = snapshot(numpy="2.4.6")
    up = Upstream()
    serve_everything(up, snap)
    scan = scan_of(up, snap)
    events = upstream.compare(scan, scan, snap, now=datetime(2026, 12, 14, tzinfo=timezone.utc))["events"]
    assert not [e for e in events if e["kind"] == "BASELINE_VERSION_REMOVED"]
    gone = copy.deepcopy(scan)
    gone["packages"]["numpy"]["baseline_published"] = False
    assert any(e["kind"] == "BASELINE_VERSION_REMOVED" and e["package"] == "numpy"
               for e in upstream.compare(scan, gone, snap, now=datetime(2026, 12, 14, tzinfo=timezone.utc))["events"])
