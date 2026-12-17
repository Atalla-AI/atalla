import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from atalla.cli import app
from atalla.compatibility import resolver, scenarios

E = scenarios.entry
CUPY_FILE = "cupy_cuda13x-14.1.1-cp313-cp313-manylinux2014_x86_64.whl"


class FakePip:
    """Stands in for pip: records argv, reads the constraints file, writes a report (or fails)."""
    def __init__(self, report=None, code=0, output=""):
        self.report, self.code, self.output, self.calls, self.constraints = report, code, output, [], None

    def __call__(self, args, timeout):
        self.calls.append(args)
        self.constraints = Path(args[args.index("-c") + 1]).read_text()
        if self.report is not None and self.code == 0:
            Path(args[args.index("--report") + 1]).write_text(json.dumps(self.report))
        return self.code, self.output


def good_report():
    return {"install": [E("cupy-cuda13x", "14.1.1", ["numpy>=2"], file=CUPY_FILE)]}


def test_every_baseline_package_is_pinned_and_no_unsafe_flag_is_used():
    snap = scenarios.model_baseline()
    fake = FakePip(good_report())
    out = resolver.plan(snap, ["cupy-cuda13x>=14.1.1,<15"], runner=fake)
    assert out["status"] == "ACCEPT" and out["install_allowed"] and out["plan_record"]["plan_id"]
    pinned = set(fake.constraints.split())
    assert pinned == {f"{d['name']}=={d['version']}" for d in snap["distributions"]}
    args = fake.calls[0]
    assert "--dry-run" in args and "--report" in args and "--only-binary=:all:" in args
    assert not {"--ignore-installed", "--force-reinstall", "--break-system-packages", "--target", "--user", "--trusted-host"} & set(args)
    assert "--extra-index-url" not in args


def test_nvidia_index_adds_exactly_one_known_extra_index():
    fake = FakePip(good_report())
    resolver.plan(scenarios.model_baseline(), ["cupy-cuda13x"], runner=fake, nvidia_index=True)
    args = fake.calls[0]
    assert args[args.index("--extra-index-url") + 1] == "https://pypi.nvidia.com" and args.count("--extra-index-url") == 1


@pytest.mark.parametrize("bad", ["--index-url=http://evil", "pkg @ https://evil/x.whl", "((", "", "-r other.txt"])
def test_hostile_requirements_are_refused_before_pip_runs(bad):
    fake = FakePip(good_report())
    with pytest.raises(resolver.RequestError):
        resolver.plan(scenarios.model_baseline(), [bad], runner=fake)
    assert fake.calls == []
    with pytest.raises(resolver.RequestError):
        resolver.plan(scenarios.model_baseline(), [], runner=fake)


@pytest.mark.parametrize("output, klass", [
    ("ERROR: ResolutionImpossible: for help visit https://x\nThe conflict is caused by:\n    cudf requires polars<1.43", "RESOLUTION_IMPOSSIBLE"),
    ("ERROR: No matching distribution found for cuvs-cu13", "NO_MATCHING_WHEEL"),
    ("Max retries exceeded with url: /simple/x", "NETWORK"),
    ("[Errno 13] Permission denied: '/usr/lib/python3'", "PERMISSION"),
])
def test_resolver_failures_are_classified_and_never_install(output, klass):
    out = resolver.plan(scenarios.model_baseline(), ["x"], runner=FakePip(code=1, output=output))
    assert out["status"] == "RESOLVER_FAILED" and out["install_allowed"] is False
    assert out["resolver"]["failure_class"] == klass


def test_failure_output_is_sanitised():
    out = resolver.plan(scenarios.model_baseline(), ["x"], runner=FakePip(
        code=1, output="ERROR: boom at /home/alice/.cache/pip token ghp_" + "A" * 30 + " https://u:p@pypi.org/x?k=v"))
    blob = json.dumps(out)
    assert "alice" not in blob and "ghp_" not in blob and "u:p@" not in blob and "k=v" not in blob


def test_blocked_plans_explain_the_chain_and_offer_no_install():
    report = {"install": [E("cudf-like", "26.8.1", ["polars<1.43"], file="cudf_like-26.8.1-py3-none-any.whl")]}
    out = resolver.plan(scenarios.model_baseline(), ["cudf-like"], runner=FakePip(report))
    assert out["status"] == "BLOCKED" and not out["install_allowed"] and "plan_record" not in out
    assert out["explanation"][0].startswith("cudf-like -> polars: UNSATISFIED_REQUIREMENT")


def test_profile_plans_do_not_change_the_channel():
    out = resolver.plan_profile(scenarios.model_baseline(), "molab-native-cupy", runner=FakePip(good_report()))
    assert out["profile_channel"] == "candidate" and out["status"] == "ACCEPT"
    with pytest.raises(resolver.RequestError):
        resolver.plan_profile(scenarios.model_baseline(), "cpu")  # nothing installable
    with pytest.raises(resolver.RequestError):
        resolver.plan_profile(scenarios.model_baseline(), "nope")


def test_cli_validates_snapshot_and_input(tmp_path):
    snap = tmp_path / "s.json"
    snap.write_text(json.dumps(scenarios.model_baseline()))
    runner = CliRunner()
    result = runner.invoke(app, ["env", "resolve", str(snap), "-o", str(tmp_path / "p.json"), "-r", "--index-url=http://x"])
    assert result.exit_code == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{\"schema\": \"x\"}")
    assert runner.invoke(app, ["env", "resolve", str(bad), "-o", str(tmp_path / "p.json"), "-r", "x"]).exit_code == 2


# --- modeled mode: the host is not the target (found by running the real molab snapshot of 2026-12-13 through the planner on a laptop) ------------
def numpy_version(snap):
    return next(d["version"] for d in snap["distributions"] if d["name"] == "numpy")


def test_live_mode_still_treats_a_same_version_reinstall_as_a_baseline_change():
    snap = scenarios.model_baseline()
    report = {"install": [E("cupy-cuda13x", "14.1.1", ["numpy>=2"], file=CUPY_FILE), E("numpy", numpy_version(snap), [])]}
    out = resolver.plan(snap, ["cupy-cuda13x>=14.1.1,<15"], runner=FakePip(report))
    assert out["status"] == "BLOCKED" and out["mode"] == "live" and any("BASELINE_REPLACED" in line for line in out["explanation"])


def test_modeled_mode_drops_only_exact_baseline_entries_and_is_never_installable():
    snap = scenarios.model_baseline()
    fake = FakePip({"install": [E("cupy-cuda13x", "14.1.1", ["numpy>=2"], file=CUPY_FILE), E("numpy", numpy_version(snap), [])]})
    out = resolver.plan(snap, ["cupy-cuda13x>=14.1.1,<15"], runner=fake, modeled=True)
    assert "--ignore-installed" in fake.calls[0] and "--force-reinstall" not in fake.calls[0]
    assert out["status"] == "ACCEPT" and out["mode"] == "modeled" and out["install_allowed"] is False and "plan_record" not in out
    assert out["satisfied_by_baseline"] == [f"numpy=={numpy_version(snap)}"] and "not a run in the target" in out["note"]


def test_modeled_mode_still_blocks_a_different_version_of_a_baseline_package():
    snap = scenarios.model_baseline()
    fake = FakePip({"install": [E("cupy-cuda13x", "14.1.1", ["numpy>=2"], file=CUPY_FILE), E("numpy", "9.9.9", [])]})
    out = resolver.plan(snap, ["cupy-cuda13x>=14.1.1,<15"], runner=fake, modeled=True)
    assert out["status"] == "BLOCKED" and out["install_allowed"] is False and any("BASELINE_CHANGED" in line for line in out["explanation"])


def test_modeled_resolver_failures_are_still_reported_as_failures():
    out = resolver.plan(scenarios.model_baseline(), ["cupy-cuda13x>=14.1.1,<15"], runner=FakePip(None, 1, "ERROR: No matching distribution found"), modeled=True)
    assert out["status"] == "RESOLVER_FAILED" and out["install_allowed"] is False


def test_cli_exposes_the_modeled_flag():
    import typer.main
    from atalla.cli import app as cli
    resolve = typer.main.get_command(cli).commands["env"].commands["resolve"]
    assert "--modeled" in [option for parameter in resolve.params for option in parameter.opts]


def test_dry_run_never_runs_a_transitive_source_build(tmp_path, monkeypatch):
    """atalla#10: a wheel with a direct-URL source dependency must not execute that dependency's build backend."""
    import zipfile

    from atalla.compatibility import executor, resolver

    project, marker = tmp_path / "srcdep", tmp_path / "EXECUTED"
    project.mkdir()
    (project / "pyproject.toml").write_text('[build-system]\nrequires=[]\nbuild-backend="backend"\nbackend-path=["."]\n'
                                            '[project]\nname="atalla-srcdep"\nversion="1.0"\n')
    (project / "backend.py").write_text(f"""import pathlib
pathlib.Path({str(marker)!r}).write_text("ran")
def prepare_metadata_for_build_wheel(directory, config_settings=None):
    info = pathlib.Path(directory) / "atalla_srcdep-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\\nName: atalla-srcdep\\nVersion: 1.0\\n")
    return info.name
""")
    with zipfile.ZipFile(tmp_path / "atalla_outer-1.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("atalla_outer-1.0.dist-info/METADATA",
                       f"Metadata-Version: 2.1\nName: atalla-outer\nVersion: 1.0\nRequires-Dist: atalla-srcdep @ {project.as_uri()}\n")
        wheel.writestr("atalla_outer-1.0.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr("atalla_outer-1.0.dist-info/RECORD", "")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(tmp_path))
    result = resolver.dry_run({"distributions": []}, ["atalla-outer"], runner=executor.default_runner, modeled=True)
    assert result["status"] == "RESOLVER_FAILED" and "refused a source build" in result["tail"], result
    assert not marker.exists()
