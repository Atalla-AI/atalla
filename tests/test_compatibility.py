"""Compatibility engine tests. CPU-only simulations over emulated metadata; none of this is GPU evidence."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from atalla.cli import app
from atalla.compatibility import commands, inventory, metrics, policy, profiles, schema, scenarios

FIXTURE = Path(__file__).parent / "fixtures" / "molab-baseline-2026-12-13.json"
FIXTURE_SHA256 = "c6ef972ff670de5cd45203529d9b9cb5b496b0083ab27640f56f93d9c098a7c6"
SOURCE_NOTEBOOK_SHA256 = "9d6572dd2872db8720a3ed76cd1c1062e0db5a243e05c797cdc0083aeaf82fa0"
TABLE = "Package  Version\n-------- -------\n{}\n"


@pytest.fixture(scope="module")
def baseline():
    return json.loads(FIXTURE.read_text())


def test_fixture_is_the_historical_384_package_baseline(baseline):
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
    assert SOURCE_NOTEBOOK_SHA256 in baseline["note"]
    versions = inventory.versions_of(baseline)
    assert len(versions) == 384
    assert (versions["torch"], versions["numpy"], versions["polars"], versions["nvidia-nvjitlink"]) == \
        ("2.11.0", "2.4.6", "2.0.0", "13.0.88")
    assert baseline["source"] == "historical-pip-list"
    assert schema.validate_snapshot(baseline) == []
    assert "requires_dist" in baseline["unknown"]  # metadata of the real baseline is genuinely unknown


def test_nothing_is_accepted_against_a_baseline_without_metadata(baseline):
    """Unknown is never proof: the historical list can only ever produce UNVERIFIED or BLOCKED."""
    report = {"install": [scenarios.entry("cupy-cuda13x", "14.1.1")]}
    verdict = policy.verify_plan(baseline, report, ["cupy-cuda13x>=14.1.1,<15"])
    assert verdict.status == policy.UNVERIFIED and len(verdict.unverified) == 384
    assert not verdict.as_dict()["install_allowed"]


@pytest.mark.parametrize("text, message", [
    ("nothing", "not pip list"),
    (TABLE.format("numpy 2.0.0 extra"), "malformed"),
    (TABLE.format("numpy not-a-version"), "invalid version"),
    (TABLE.format("Foo_Bar 1.0\nfoo-bar 1.0"), "duplicate"),
])
def test_pip_list_parser_rejects_bad_input(text, message):
    with pytest.raises(inventory.InventoryError, match=message):
        inventory.parse_pip_list(text)


def test_canonical_names_and_fingerprint_ignore_time():
    a = inventory.snapshot_from_versions({"Foo_Bar": "1.0"}, source="emulated", captured="2026-01-01T00:00:00Z")
    b = inventory.snapshot_from_versions({"foo-bar": "1.0"}, source="emulated", captured="2027-01-01T00:00:00Z")
    assert a["fingerprint"] == b["fingerprint"]
    c = inventory.snapshot_from_versions({"foo-bar": "1.1"}, source="emulated")
    assert c["fingerprint"] != a["fingerprint"]


@pytest.mark.parametrize("scenario", scenarios.scenarios(), ids=lambda s: s["id"])
def test_every_scenario_is_classified_as_expected(scenario):
    result = next(r for r in scenarios.run_all() if r["id"] == scenario["id"])
    assert result["actual"] == result["expected"]
    # zero unsafe installs: only an explicit ACCEPT may ever allow an install
    assert result["install_allowed"] == (scenario["expected"] == policy.ACCEPT)


def test_scenario_population_is_frozen_and_scored():
    results = scenarios.run_all()
    assert len(results) == 28
    coverage = metrics.safe_plan_coverage(results)
    assert (coverage["numerator"], coverage["denominator"], coverage["failures"]) == (28, 28, [])


def test_torch_extras_chain_is_enforced_not_just_pip_check():
    base = scenarios.model_baseline()
    # nothing in the report touches torch or cuda-toolkit; the only thing wrong is the extras-derived pin
    verdict = policy.verify_plan(base, {"install": [scenarios.entry("x", "1", ["nvidia-nvjitlink>=13.4"])]}, ["x"])
    assert verdict.codes() == {"UNSATISFIED_REQUIREMENT"}
    assert verdict.violations[0]["chain"] == ["x", "nvidia-nvjitlink"]
    # an extras-derived inconsistency inside the baseline is found via torch -> cuda-toolkit[nvjitlink] -> nvjitlink
    broken = copy.deepcopy(base)
    next(d for d in broken["distributions"] if d["name"] == "nvidia-nvjitlink")["version"] = "13.5.79"
    broken["fingerprint"] = inventory.fingerprint(broken)
    verdict = policy.verify_plan(broken, {"install": [scenarios.entry("x", "1")]}, ["x"])
    assert any(v["package"] == "nvidia-nvjitlink" for v in verdict.violations)


def test_hashed_requirements_only_for_complete_hashes():
    report = {"install": [scenarios.entry("cupy", "14.1.1")]}
    assert policy.hashed_requirements(report) == [f"cupy==14.1.1 --hash=sha256:{scenarios.SHA}"]
    with pytest.raises(ValueError):
        policy.hashed_requirements({"install": [scenarios.entry("cupy", "14.1.1", sha=None)]})


@pytest.mark.parametrize("text, kind", [
    ("ERROR: ResolutionImpossible: for help visit", "RESOLUTION_IMPOSSIBLE"),
    ("ERROR: No matching distribution found for cuvs", "NO_MATCHING_WHEEL"),
    ("Max retries exceeded with url", "NETWORK"),
    ("[Errno 13] Permission denied: '/usr/lib'", "PERMISSION"),
    ("cudaErrorInsufficientDriver", "HARDWARE_OR_ABI"),
    ("something odd", "UNKNOWN"),
])
def test_resolver_failure_classes_are_distinct(text, kind):
    assert policy.classify_resolver_failure(text) == kind


def test_live_snapshot_is_sanitised_and_stable():
    first = inventory.collect_live(with_gpu=False)
    second = inventory.collect_live(with_gpu=False)
    assert schema.validate_snapshot(first) == []
    assert first["fingerprint"] == second["fingerprint"]
    blob = json.dumps(first)
    for needle in ("/home/", "/media/", "HOME", "PATH="):
        assert needle not in blob
    assert first["gpu"] is None and "gpu" in first["unknown"]  # not observed, so recorded as unknown, not invented


def test_snapshot_validation_catches_tampering_and_secrets(baseline):
    tampered = copy.deepcopy(baseline)
    tampered["distributions"][0]["version"] = "999"
    assert any("fingerprint" in p for p in schema.validate_snapshot(tampered))
    leaky = copy.deepcopy(baseline)
    leaky["environ"] = {"TOKEN": "x"}
    assert any("forbidden key" in p for p in schema.validate_snapshot(leaky))
    duplicated = copy.deepcopy(baseline)
    duplicated["distributions"].append(dict(duplicated["distributions"][0]))
    assert any("duplicate" in p for p in schema.validate_snapshot(duplicated))


def evidence(**changes):
    doc = {"schema": schema.EVIDENCE_SCHEMA, "gate": "MOLAB_NATIVE_GPU_VALIDATED", "sdk_commit": "a" * 40,
           "snapshot_fingerprint": "b" * 64, "hardware": "gpu", "backends": {"dedupe": "cupy-gpu"},
           "checks": {"cpu": {"passed": 49, "total": 49}, "gpu": {"passed": 26, "total": 26}}, "result": "PASS"}
    doc.update(changes)
    return doc


def gpu_snapshot():
    snap = inventory.snapshot_from_versions({"cupy-cuda13x": "14.1.1"}, source="live-inventory")
    snap["gpu"] = {"model": "x", "compute_capability": "12.0", "memory_mib": "1", "driver": "595"}
    snap["fingerprint"] = inventory.fingerprint(snap)
    return snap


def test_evidence_acceptance_and_rejections():
    snap = gpu_snapshot()
    good = evidence(snapshot_fingerprint=snap["fingerprint"])
    assert schema.validate_evidence(good, snapshot=snap, sdk_commit="a" * 40) == []
    assert any("mixed identity" in p for p in schema.validate_evidence(good, snapshot=snap, sdk_commit="c" * 40))
    assert any("does not match the supplied snapshot" in p for p in schema.validate_evidence(evidence(), snapshot=snap))
    assert any("stand-in" in p for p in schema.validate_evidence(
        evidence(snapshot_fingerprint=snap["fingerprint"], backends={"dedupe": "numpy"}), snapshot=snap))
    assert any("hardware" in p for p in schema.validate_evidence(evidence(hardware="cpu")))
    cpu_snap = inventory.snapshot_from_versions({"a": "1"}, source="emulated")
    assert any("live inventory" in p for p in schema.validate_evidence(
        evidence(snapshot_fingerprint=cpu_snap["fingerprint"]), snapshot=cpu_snap))
    assert any("contradicts" in p for p in schema.validate_evidence(
        evidence(checks={"gpu": {"passed": 25, "total": 26}})))
    assert schema.validate_evidence({"schema": "x"})  # wrong schema


def test_profiles_never_claim_stable_without_gpu_evidence():
    assert profiles.manifest()["stable"] is None
    for name in ("molab-native-cupy", "molab-native-cuvs", "full-rapids", "native-sm120-experimental"):
        assert profiles.PROFILES[name]["channel"] != "validated"
        with pytest.raises(ValueError):
            profiles.manifest(stable=name)
    assert profiles.PROFILES["full-rapids"]["channel"] == "blocked"
    assert profiles.PROFILES["full-rapids"]["packages"]  # blocked, not deleted


def test_metrics_count_blocked_and_unknown_against_readiness():
    catalog = [{"id": "a", "profile": "molab-native-cupy"}, {"id": "b", "profile": "molab-native-cuvs"},
               {"id": "c", "profile": "full-rapids"}, {"id": "d", "profile": "full-rapids"},
               {"id": "e", "profile": "full-rapids", "required": False}]
    result = metrics.native_readiness(catalog, {"a": "READY", "b": "READY", "c": "BLOCKED", "e": "READY"})
    assert (result["numerator"], result["denominator"]) == (2, 4)
    assert result["blocked"] == ["c"] and result["unknown"] == ["d"]
    assert result["minimal_native"]["value"] == 1.0 and result["full_rapids"]["value"] == 0.0


def test_gpu_first_attempt_ignores_retries_and_flags_small_samples():
    attempts = [{"case": "c1", "snapshot": "s1", "passed": False}, {"case": "c1", "snapshot": "s1", "passed": True},
                {"case": "c2", "snapshot": "s1", "passed": True}]
    result = metrics.gpu_first_attempt(attempts)
    assert (result["numerator"], result["denominator"]) == (1, 2)
    assert result["sufficient_sample"] is False and "insufficient" in result["note"]
    assert metrics.gpu_first_attempt([])["value"] is None
    low, high = metrics.wilson(9, 10)
    assert low < 0.9 < high


def test_cli_contract(tmp_path, baseline):
    runner = CliRunner()
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps(scenarios.model_baseline()))
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"install": [scenarios.entry("cupy", "14.1.1", ["numpy>=2"])]}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"install": [scenarios.entry("x", "1"), scenarios.entry("numba", "0.64.0")]}))
    ok = runner.invoke(app, ["env", "plan", str(snap), str(good), "-r", "cupy"])
    assert ok.exit_code == 0 and json.loads(ok.output)["install_allowed"] is True
    refused = runner.invoke(app, ["env", "plan", str(snap), str(bad), "-r", "x"])
    assert refused.exit_code == 3 and json.loads(refused.output)["install_allowed"] is False
    assert runner.invoke(app, ["env", "verify", str(snap)]).exit_code == 0
    assert runner.invoke(app, ["env", "diff", str(snap), str(snap)]).exit_code == 0
    other = tmp_path / "other.json"
    changed = scenarios.model_baseline()
    changed["distributions"][0]["version"] = "9.9"
    inventory.seal(changed)
    other.write_text(json.dumps(changed))
    assert runner.invoke(app, ["env", "diff", str(snap), str(other)]).exit_code == 1
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"schema": "nope"}))
    assert runner.invoke(app, ["env", "verify", str(junk)]).exit_code == 2
    assert json.loads(runner.invoke(app, ["env", "report"]).output)["A"]["value"] == 1.0
    assert runner.invoke(app, ["env", "profiles"]).exit_code == 0


def test_individual_rapids_and_inference_profiles_are_never_validated_and_blocked_ones_keep_their_packages():
    names = ("rapids-cudf", "rapids-cudf-polars", "rapids-dask-cudf", "rapids-cuml", "rapids-cugraph", "rapids-rmm",
             "inference-sm120-vllm", "rapids-inference-coexistence")
    for name in names:
        profile = profiles.PROFILES[name]
        assert profile["channel"] != "validated" and profile["provider"] == "molab"
        assert profile["packages"] and "live-dry-run" in profile["evidence"]
        if name != "rapids-rmm":
            assert profile["channel"] == "blocked" and "BLOCKED_DEPENDENCY" in profile["note"]
    assert "numba==0.65.0" in profiles.PROFILES["rapids-inference-coexistence"]["note"]
    assert profiles.manifest()["stable"] is None


def test_dec15_profiles_claim_nothing_validated_and_keep_vllm_separate():
    from atalla.compatibility import profiles

    for name in ("rapids-cupy", "rapids-cuvs", "inference-sm120-vllm-atalla-owned", "inference-transformers-reference", "gpu-data-inference-combined"):
        entry = profiles.PROFILES[name]
        assert entry["channel"] in {"candidate", "experimental", "blocked"}, name  # one incremental session is not validation
        assert entry["provider"] == "molab"
    assert profiles.PROFILES["inference-sm120-vllm-atalla-owned"]["channel"] == "blocked"
    reference = profiles.PROFILES["inference-transformers-reference"]
    assert "REFERENCE ONLY" in reference["note"] and "VLLM_SM120_VALIDATED" in reference["note"]
    assert not any("vllm" in package for package in reference["packages"])
    assert profiles.manifest()["stable"] is None
