"""Phase-2 hardening: fingerprints, wheel identity, markers, NVIDIA index scope, freshness, guarded install, mutation checks."""

import copy
import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from atalla.compatibility import executor, inventory, policy, scenarios, schema
from atalla.compatibility.sanitize import sanitize

E = scenarios.entry
SRC = Path(policy.__file__)


def base():
    return scenarios.model_baseline()


def plan_for(report, requested, snapshot=None):
    snapshot = snapshot or base()
    return policy.verify_plan(snapshot, report, requested)


# ---- fingerprints -------------------------------------------------------------------------------------------------
def test_three_fingerprints_move_independently():
    a = base()
    b = copy.deepcopy(a)
    next(d for d in b["distributions"] if d["name"] == "torch")["requires_dist"] = ["numpy", "triton"]  # same versions
    inventory.seal(b)
    assert a["fingerprints"]["versions"] == b["fingerprints"]["versions"]
    assert a["fingerprints"]["metadata"] != b["fingerprints"]["metadata"]
    assert inventory.diff(a, b)["metadata_changed_same_version"] == ["torch"]
    assert not inventory.diff(a, b)["identical"]
    c = copy.deepcopy(a)
    c["gpu"] = {"model": "RTX", "compute_capability": "12.0", "memory_mib": "97887", "driver": "595.71.05"}
    inventory.seal(c)
    d = copy.deepcopy(c)
    d["gpu"]["driver"] = "600.1"
    inventory.seal(d)
    assert a["fingerprints"]["environment"] != c["fingerprints"]["environment"] != d["fingerprints"]["environment"]
    assert c["fingerprints"]["versions"] == d["fingerprints"]["versions"] == a["fingerprints"]["versions"]
    assert c["fingerprints"]["metadata"] == a["fingerprints"]["metadata"]


def test_wheel_identity_and_record_digest_enter_the_metadata_fingerprint():
    a, b = base(), base()
    next(d for d in b["distributions"] if d["name"] == "numpy")["record_sha256"] = "c" * 64
    inventory.seal(b)
    assert a["fingerprints"]["metadata"] != b["fingerprints"]["metadata"]


def test_empty_requirements_are_not_unknown_metadata():
    assert inventory.requires_digest([]) is not None
    assert inventory.requires_digest(None) is None
    snap = base()
    assert all(d["requires_dist"] is not None for d in snap["distributions"])  # genuinely empty, so verifiable
    assert plan_for({"install": [E("x", "1")]}, ["x"]).status == policy.ACCEPT


def test_snapshot_validation_rejects_malformed_and_inconsistent_metadata():
    snap = base()
    bad = copy.deepcopy(snap)
    bad["distributions"][0]["requires_dist"] = ["not a requirement ((("]
    assert any("malformed requirement" in p for p in schema.validate_snapshot(bad))
    bad = copy.deepcopy(snap)
    bad["distributions"][0]["requires_dist"] = "numpy"
    assert any("list of strings" in p for p in schema.validate_snapshot(bad))
    bad = copy.deepcopy(snap)
    bad["distributions"][0]["provides_extra"] = ["a", "a"]
    assert any("unique" in p for p in schema.validate_snapshot(bad))
    bad = copy.deepcopy(snap)
    bad["distributions"][0]["record_sha256"] = "XYZ"
    assert any("record_sha256" in p for p in schema.validate_snapshot(bad))
    bad = copy.deepcopy(snap)
    bad["fingerprints"]["metadata"] = "0" * 64
    assert any("fingerprints" in p for p in schema.validate_snapshot(bad))
    assert schema.validate_snapshot(snap) == []


# ---- wheel ABI / platform / identity -------------------------------------------------------------------------------
@pytest.mark.parametrize("file, ok", [
    ("x-1-py3-none-any.whl", True),
    ("x-1-cp313-cp313-manylinux2014_x86_64.whl", True),
    ("x-1-cp313-cp313-manylinux_2_28_x86_64.whl", True),
    ("x-1-cp39-abi3-manylinux_2_17_x86_64.whl", True),
    ("x-1-cp313-cp313-manylinux_2_99_x86_64.whl", False),   # needs a newer glibc than the target's 2.41
    ("x-1-cp312-cp312-manylinux2014_x86_64.whl", False),    # wrong interpreter ABI
    ("x-1-cp313-cp313-manylinux2014_aarch64.whl", False),   # wrong CPU architecture
    ("x-1-cp313-cp313-musllinux_1_2_x86_64.whl", False),
    ("x-1-cp313-cp313-win_amd64.whl", False),
    ("x-1-cp314-abi3-manylinux2014_x86_64.whl", False),     # newer interpreter than the target
])
def test_wheel_tags_are_checked_against_the_target(file, ok):
    verdict = plan_for({"install": [E("x", "1", file=file)]}, ["x"])
    assert (verdict.status == policy.ACCEPT) == ok
    if not ok:
        assert "WHEEL_INCOMPATIBLE" in verdict.codes()


def test_wheel_name_must_match_metadata_and_parse():
    assert "WHEEL_IDENTITY_MISMATCH" in plan_for({"install": [E("x", "1", file="y-1-py3-none-any.whl")]}, ["x"]).codes()
    assert "WHEEL_IDENTITY_MISMATCH" in plan_for({"install": [E("x", "1", file="x-2-py3-none-any.whl")]}, ["x"]).codes()
    assert "INVALID_WHEEL_NAME" in plan_for({"install": [E("x", "1", file="nonsense.whl")]}, ["x"]).codes()


def test_unknown_target_platform_is_unverified_not_accepted():
    snap = base()
    snap["platform"]["glibc"] = None
    inventory.seal(snap)
    verdict = plan_for({"install": [E("x", "1", file="x-1-cp313-cp313-manylinux_2_28_x86_64.whl")]}, ["x"], snap)
    assert verdict.status == policy.UNVERIFIED and "target-wheel-tags" in verdict.unverified


def test_requires_python_is_checked_against_the_target():
    entry = E("x", "1")
    entry["metadata"]["requires_python"] = ">=3.14"
    assert "PYTHON_REQUIRES" in plan_for({"install": [entry]}, ["x"]).codes()
    entry["metadata"]["requires_python"] = ">=3.10"
    assert plan_for({"install": [entry]}, ["x"]).status == policy.ACCEPT


# ---- hashes and metadata strictness --------------------------------------------------------------------------------
@pytest.mark.parametrize("sha", ["a" * 63, "A" * 64, "g" * 64, "a" * 65, "sha256:" + "a" * 64])
def test_sha256_syntax_is_validated(sha):
    assert "HASH_INVALID" in plan_for({"install": [E("x", "1", sha=sha)]}, ["x"]).codes()


def test_missing_metadata_is_unknown_and_blocked():
    entry = E("x", "1")
    del entry["metadata"]["requires_dist"]
    assert "METADATA_UNAVAILABLE" in plan_for({"install": [entry]}, ["x"]).codes()
    entry["metadata"]["metadata_version"] = "2.4"  # pip's own metadata: absent Requires-Dist means none
    assert plan_for({"install": [entry]}, ["x"]).status == policy.ACCEPT
    explicit_empty = E("x", "1", [])
    assert plan_for({"install": [explicit_empty]}, ["x"]).status == policy.ACCEPT


def test_malformed_and_ambiguous_metadata_is_rejected():
    entry = E("x", "1")
    entry["metadata"]["requires_dist"] = "numpy"
    assert "MALFORMED_METADATA" in plan_for({"install": [entry]}, ["x"]).codes()
    entry = E("x", "1")
    entry["metadata"]["provides_extra"] = ["gpu", "GPU"]
    assert "MALFORMED_METADATA" in plan_for({"install": [entry]}, ["x"]).codes()
    entry = E("x", "1", ["(((bad"])
    assert "INVALID_METADATA" in plan_for({"install": [entry]}, ["x"]).codes()
    entry = E("x", "1")
    entry["metadata"]["provides_extra"] = ["gpu"]
    assert "UNKNOWN_EXTRA" in plan_for({"install": [entry]}, ["x[cuda]"]).codes()


# ---- target-only markers ------------------------------------------------------------------------------------------
def test_markers_use_the_target_not_the_host():
    snap = base()
    snap["platform"].update(machine="aarch64")  # the planner host is not aarch64
    inventory.seal(snap)
    needs_arm = E("x", "1", ['ghost; platform_machine == "aarch64"'])
    assert "MISSING_DEPENDENCY" in plan_for({"install": [needs_arm]}, ["x"], snap).codes()  # active on the target
    host_only = E("x", "1", ['ghost; platform_machine == "x86_64"'])
    assert plan_for({"install": [host_only]}, ["x"], snap).status == policy.ACCEPT  # inactive on the target


def test_unobserved_target_fields_are_undeterminable_never_inherited():
    snap = base()
    entry = E("x", "1", ['ghost; platform_release >= "6"'])  # snapshot has no platform_release
    verdict = plan_for({"install": [entry]}, ["x"], snap)
    assert "MARKER_UNDETERMINABLE" in verdict.codes() and not verdict.as_dict()["install_allowed"]
    assert "platform_release" not in verdict.marker_fields_known
    no_os = base()
    no_os["platform"]["os"] = None
    inventory.seal(no_os)
    assert "MARKER_UNDETERMINABLE" in plan_for({"install": [E("x", "1", ['ghost; sys_platform == "win32"'])]}, ["x"], no_os).codes()
    # a baseline package whose marker cannot be decided makes the whole plan UNVERIFIED
    retained = base()
    next(d for d in retained["distributions"] if d["name"] == "numba")["requires_dist"] = ['ghost; platform_version != ""']
    inventory.seal(retained)
    assert plan_for({"install": [E("x", "1")]}, ["x"], retained).status == policy.UNVERIFIED


# ---- pre-existing conflicts ---------------------------------------------------------------------------------------
def broken_numba():
    snap = base()
    next(d for d in snap["distributions"] if d["name"] == "numba")["requires_dist"] = ["numpy>=99"]
    return inventory.seal(snap)


def test_preexisting_conflict_is_recorded_and_blocks_only_when_it_touches_the_profile():
    snap = broken_numba()
    outside = plan_for({"install": [E("x", "1")]}, ["x"], snap)
    assert outside.status == policy.ACCEPT and outside.preexisting[0]["requirer"] == "numba"
    inside = plan_for({"install": [E("x", "1", ["numpy"])]}, ["x"], snap)  # numpy is in x's closure
    assert inside.status == policy.BLOCKED and "PREEXISTING_CONFLICT" in inside.codes()
    via_numba = plan_for({"install": [E("x", "1", ["numba"])]}, ["x"], snap)
    assert "PREEXISTING_CONFLICT" in via_numba.codes()


# ---- NVIDIA index ------------------------------------------------------------------------------------------------
NV = "https://pypi.nvidia.com/nvidia_x-1-py3-none-any.whl"


def test_nvidia_index_is_opt_in_and_name_scoped():
    entry = E("nvidia-x", "1", url=NV)
    assert "UNTRUSTED_ORIGIN" in plan_for({"install": [entry]}, ["nvidia-x"]).codes()
    allowed = policy.verify_plan(base(), {"install": [entry]}, ["nvidia-x"], nvidia_index=True)
    assert allowed.status == policy.ACCEPT and allowed.nvidia_index_used
    confusion = E("requests", "1", url="https://pypi.nvidia.com/requests-1-py3-none-any.whl")
    assert "UNTRUSTED_ORIGIN" in policy.verify_plan(base(), {"install": [confusion]}, ["requests"], nvidia_index=True).codes()
    other = E("nvidia-x", "1", url="https://pypi.nvidia.com.evil.example/nvidia_x-1-py3-none-any.whl")
    assert "UNTRUSTED_ORIGIN" in policy.verify_plan(base(), {"install": [other]}, ["nvidia-x"], nvidia_index=True).codes()


# ---- sanitising ---------------------------------------------------------------------------------------------------
def test_sanitize_removes_credentials_paths_tokens_and_uuids():
    raw = ("fetch https://user:pw@files.pythonhosted.org/p/x.whl?token=abc#frag failed in /home/waqasm86/work/x.py "
           "ghp_" + "A" * 30 + " GPU-12345678-1234-1234-1234-123456789012 /media/waqasm86/External1/a /tmp/pytest-of-x/y")
    clean = sanitize(raw)
    for secret in ("user:pw", "token=abc", "frag", "waqasm86", "ghp_", "12345678-1234", "/tmp/pytest"):
        assert secret not in clean
    assert "files.pythonhosted.org/p/x.whl" in clean


def test_live_snapshot_carries_wheel_identity_when_available():
    live = inventory.collect_live(with_gpu=False)
    assert schema.validate_snapshot(live) == []
    assert any(d["record_sha256"] for d in live["distributions"])
    assert set(live["fingerprints"]) == {"versions", "metadata", "environment"}


# ---- freshness and guarded install --------------------------------------------------------------------------------
def planned(requested=("cupy",)):
    snap = base()
    report = {"install": [E("cupy", "14.1.1", ["numpy>=2"], file="cupy-14.1.1-cp313-cp313-manylinux2014_x86_64.whl")]}
    verdict = policy.verify_plan(snap, report, list(requested))
    assert verdict.status == policy.ACCEPT
    return snap, report, executor.make_plan_record(snap, report, list(requested), verdict)


def with_added(snap, name, version):
    out = copy.deepcopy(snap)
    out["distributions"].append({"name": name, "version": version, "requires_dist": [], "provides_extra": [],
                                 "metadata_digest": inventory.requires_digest([]), "wheel_tags": None, "record_sha256": None})
    return inventory.seal(out)




def test_freshness_checks():
    snap, report, plan = planned()
    assert executor.check_freshness(plan, snap, report, ["cupy"], now=datetime.now(timezone.utc)) == []
    assert any("PLAN_STALE" in p for p in executor.check_freshness(plan, snap, report, ["cupy"], now=datetime.now(timezone.utc) + timedelta(hours=2)))
    changed = with_added(snap, "other", "1")
    assert any("ENV_CHANGED" in p for p in executor.check_freshness(plan, changed, report, ["cupy"], now=datetime.now(timezone.utc)))
    assert any("REQUEST_CHANGED" in p for p in executor.check_freshness(plan, snap, report, ["cupy", "x"], now=datetime.now(timezone.utc)))
    swapped = copy.deepcopy(report)
    swapped["install"][0]["download_info"]["archive_info"]["hashes"]["sha256"] = "d" * 64
    assert any("ARTIFACT_MISMATCH" in p for p in executor.check_freshness(plan, snap, swapped, ["cupy"], now=datetime.now(timezone.utc)))
    assert executor.check_freshness({"schema": "x"}, snap, report, ["cupy"]) == ["plan is not an ACCEPT plan record"]


class Fake:
    """Injected snapshotter and runner; nothing real is installed."""
    def __init__(self, snap, after, code=0):
        self.states, self.code, self.calls = [snap, after], code, []

    def snapshotter(self):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def runner(self, args, timeout):
        self.calls.append(args)
        return self.code, "output"


def run_install(fake, plan, report, confirm=True):
    return executor.install(plan, report, ["cupy"], confirm=confirm, snapshotter=fake.snapshotter, runner=fake.runner, now=datetime.now(timezone.utc))


def test_plan_from_the_future_is_rejected_but_small_skew_is_tolerated():
    snap, report, plan = planned()
    created = datetime.strptime(plan["created"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert executor.check_freshness(plan, snap, report, ["cupy"], now=created - timedelta(seconds=30)) == []
    assert any("PLAN_STALE" in p for p in executor.check_freshness(plan, snap, report, ["cupy"], now=created - timedelta(hours=1)))


def test_install_needs_confirmation_and_fresh_plan():
    snap, report, plan = planned()
    fake = Fake(snap, snap)
    assert run_install(fake, plan, report, confirm=False)["status"] == "REFUSED" and fake.calls == []
    stale = Fake(with_added(snap, "other", "1"), snap)
    assert run_install(stale, plan, report)["status"] == "REFUSED" and stale.calls == []


def test_install_success_failure_and_partial_states():
    snap, report, plan = planned()
    ok = Fake(snap, with_added(snap, "cupy", "14.1.1"))
    result = run_install(ok, plan, report)
    assert result["status"] == "INSTALLED"
    args = ok.calls[0]
    for flag in ("--no-deps", "--require-hashes", "--only-binary=:all:", "--no-input"):
        assert flag in args
    assert not {"--force-reinstall", "--ignore-installed", "--break-system-packages", "--target", "--user"} & set(args)
    failed = Fake(snap, snap, code=1)
    assert run_install(failed, plan, report)["status"] == "FAILED_CLEAN"
    partial = Fake(snap, with_added(snap, "numpy-extra", "1"), code=1)  # pip died after adding something
    dirty = run_install(partial, plan, report)
    assert dirty["status"] == "DIRTY" and "fresh platform session" in dirty["advice"] and len(partial.calls) == 1
    surprise = Fake(snap, with_added(snap, "unplanned", "9"), code=0)  # exit 0 but not what was planned: not a success
    assert run_install(surprise, plan, report)["status"] == "DIRTY"
    changed = copy.deepcopy(with_added(snap, "cupy", "14.1.1"))
    next(d for d in changed["distributions"] if d["name"] == "numpy")["version"] = "2.5.0"
    inventory.seal(changed)
    result = run_install(Fake(snap, changed), plan, report)
    assert result["status"] == "DIRTY" and result["post"]["baseline_changed"] == ["numpy"]


def test_post_install_classification():
    snap, _, _ = planned()
    added = with_added(snap, "cupy", "14.1.1")
    assert policy.verify_post_install(snap, snap, [])["status"] == "UNCHANGED"
    assert policy.verify_post_install(snap, added, [{"name": "cupy", "version": "14.1.1"}])["status"] == "CLEAN"
    assert policy.verify_post_install(snap, added, [{"name": "cupy", "version": "14.1.0"}])["status"] == "DIRTY"
    removed = copy.deepcopy(snap)
    removed["distributions"] = [d for d in removed["distributions"] if d["name"] != "pip"]
    assert policy.verify_post_install(snap, inventory.seal(removed), [])["baseline_removed"] == ["pip"]


# ---- invariants and mutation checks -------------------------------------------------------------------------------
def test_baseline_unchanged_is_an_explicit_invariant():
    assert plan_for({"install": [E("x", "1")]}, ["x"]).baseline_unchanged
    changed = plan_for({"install": [E("x", "1"), E("numpy", "2.5.0")]}, ["x"])
    assert not changed.baseline_unchanged and not changed.as_dict()["install_allowed"]


MUTATIONS = {
    "baseline change allowed": ('violate("BASELINE_REPLACED" if same else "BASELINE_CHANGED", dist.name,', 'violate("NOTE", dist.name,'),
    "baseline check skipped": ("if dist.name in base_names:", "if False:"),
    "host check removed": ("or not _host_ok(url, allowed)", ""),
    "extras not propagated": ("new_extras = {e.lower() for e in req.extras} - final[dep].extras_requested", "new_extras = set()"),
    "unknown metadata accepted": ("status = BLOCKED if violations else (UNVERIFIED if unverified else ACCEPT)",
                                  "status = BLOCKED if violations else ACCEPT"),
    "wheel tags ignored": ("if not any(s is True for s in states):", "if False:"),
    "hash syntax ignored": ("elif digest and not _SHA256.fullmatch(digest):", "elif False:"),
    "host markers inherited": ("if needed - set(env):", "if False:"),
    "preexisting ignored": ("if item[\"package\"] in closure or item[\"requirer\"] in closure:", "if False:"),
    # not listed: "if dep not in queued" only de-duplicates the work queue (an equivalent mutant). Termination on cycles rests on the
    # extras subtraction above; breaking that would hang rather than fail, so it is covered by the p2-cycle-terminates scenario instead.
}


def mutant(source):
    module = types.ModuleType("atalla.compatibility._mutant")
    module.__package__ = "atalla.compatibility"
    sys.modules[module.__name__] = module  # dataclasses resolve their module through sys.modules
    try:
        exec(compile(source, "<mutant>", "exec"), module.__dict__)  # noqa: S102 - test-only, our own source text
    finally:
        sys.modules.pop(module.__name__, None)
    return module


@pytest.mark.parametrize("label", sorted(MUTATIONS))
def test_every_mutation_is_caught(label):
    old, new = MUTATIONS[label]
    source = SRC.read_text()
    assert source.count(old) == 1, f"mutation target not found exactly once: {label}"  # a no-op mutation would prove nothing
    population = scenarios.scenarios() + EXTRA
    try:
        results = scenarios.run_all(verify=mutant(source.replace(old, new)).verify_plan, population=population)
    except RecursionError:
        return  # also a detected failure
    wrong = [r["id"] for r in results if r["actual"] != r["expected"]]
    assert wrong, f"mutation '{label}' survived: no scenario noticed"
    clean = scenarios.run_all(population=population)
    assert [r for r in clean if r["actual"] != r["expected"]] == []


def _arm():
    snap = base()
    snap["platform"]["machine"] = "aarch64"
    return inventory.seal(snap)


EXTRA = [
    {"id": "p2-wheel-wrong-abi", "requested": ["x"], "expected": "BLOCKED:WHEEL_INCOMPATIBLE", "baseline": None,
     "report": {"install": [E("x", "1", file="x-1-cp312-cp312-manylinux2014_x86_64.whl")]}},
    {"id": "p2-bad-sha", "requested": ["x"], "expected": "BLOCKED:HASH_INVALID", "baseline": None,
     "report": {"install": [E("x", "1", sha="A" * 64)]}},
    {"id": "p2-host-marker-not-inherited", "requested": ["x"], "expected": policy.ACCEPT, "baseline": _arm(),
     "report": {"install": [E("x", "1", ['ghost; platform_machine == "x86_64"'], file="x-1-py3-none-any.whl")]}},
    {"id": "p2-unobserved-marker-field", "requested": ["x"], "expected": "BLOCKED:MARKER_UNDETERMINABLE", "baseline": None,
     "report": {"install": [E("x", "1", ['ghost; platform_release >= "6"'])]}},
    {"id": "p2-preexisting-in-closure", "requested": ["x"], "expected": "BLOCKED:PREEXISTING_CONFLICT", "baseline": broken_numba(),
     "report": {"install": [E("x", "1", ["numpy"])]}},
    {"id": "p2-extras-pin-through-torch-chain", "requested": ["x"], "expected": "BLOCKED:UNSATISFIED_REQUIREMENT", "baseline": None,
     "report": {"install": [E("x", "1", ["nvidia-nvjitlink>=13.4"])]}},
    {"id": "p2-unknown-metadata-unverified", "requested": ["x"], "expected": policy.UNVERIFIED,
     "baseline": (lambda s: (next(d for d in s["distributions"] if d["name"] == "pip").update(requires_dist=None), inventory.seal(s))[1])(base()),
     "report": {"install": [E("x", "1")]}},
    {"id": "p2-cycle-terminates", "requested": ["a[x]"], "expected": policy.ACCEPT, "baseline": None,
     "report": {"install": [E("a", "1", ['b[y]; extra == "x"'], extras=["x"]), E("b", "1", ['a[x]; extra == "y"'])]}},
    {"id": "p2-fixed-point-extras", "requested": ["a"], "expected": "BLOCKED:MISSING_DEPENDENCY", "baseline": None,
     "report": {"install": [E("a", "1", ['b[y]']), E("b", "1", ['ghost; extra == "y"'])]}},
]


def test_phase2_scenarios_and_frozen_28_are_separate():
    assert len(scenarios.scenarios()) == 28
    assert all(r["actual"] == r["expected"] for r in scenarios.run_all(population=EXTRA))
