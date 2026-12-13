"""Protocol tests for the isolated RAPIDS worker backend.

A FAKE worker stands in for the GPU: these tests prove the parent-side protocol, validation, error
classification, fallback and CPU-only behavior. They are NOT GPU validation; real GPU evidence comes only
from the founder-run molab notebooks.
"""

import hashlib
import json
import subprocess
import sys
import textwrap

import polars as pl
import pytest

from atalla.capabilities import registry
from atalla.engines import rapids, rapids_worker
from atalla.exceptions import EngineUnavailableError, ExecutionError

FAKE = '''
import hashlib, json, sys, time
from pathlib import Path
sys.path[:0] = {paths!r}
import polars as pl
MODE = {mode!r}
request = json.loads(Path(sys.argv[1]).read_text())
workdir = Path(sys.argv[3])
response = {{"protocol": "atalla.rapids-worker/1", "worker_version": "fake", "request_id": request["request_id"],
            "status": "ok", "op": request["op"], "backend": "rapids-diagnostic-gpu" if request["op"] == "probe" else "cudf-gpu", "synchronized": True,
            "device": {{"name": "FAKE GPU (protocol test)", "compute_capability": "120", "driver_version": 13020,
                       "runtime_version": 13020}}, "versions": {{"cudf-cu13": "0.0-fake"}}, "seconds": 0.01}}
if request["op"] == "probe":
    response["result"] = {{"available": {{"cupy": True, "cudf": True, "cuvs": False}}}}
if "input" in request:
    response["input_sha256"] = request["input"]["sha256"]
    frame = pl.read_parquet(workdir / request["input"]["path"])
    if request["op"] == "dedupe_exact":
        keep = frame.select(pl.struct(frame.columns).is_first_distinct()).to_series()
    else:
        p = request["params"]
        keep = frame[p["column"]] > p["value"]
    keep = keep.fill_null(False)
    if MODE == "short_mask":
        keep = keep.head(1)
    pl.DataFrame({{"keep": keep}}).write_parquet(workdir / "mask.parquet")
    data = (workdir / "mask.parquet").read_bytes()
    response["output"] = {{"path": "../escape.parquet" if MODE == "escape" else "mask.parquet",
                         "sha256": "0" * 64 if MODE == "bad_hash" else hashlib.sha256(data).hexdigest(),
                         "rows": keep.len()}}
if MODE == "timeout":
    time.sleep(30)
elif MODE == "corrupt":
    Path(sys.argv[2]).write_text("{{not json")
    sys.exit(0)
elif MODE == "none":
    sys.exit(0)
elif MODE == "wrong_id":
    response["request_id"] = "someone-else"
elif MODE == "cpu_backend":
    response["backend"] = "polars-cpu"
elif MODE == "unsynchronized":
    response["synchronized"] = False
elif MODE == "wrong_input_echo":
    response["input_sha256"] = "f" * 64
elif MODE in ("driver", "driver_on_input") and (MODE == "driver" or "input" in request):
    response = {{"protocol": "atalla.rapids-worker/1", "request_id": request["request_id"], "status": "error",
                "error": {{"code": "INSUFFICIENT_DRIVER", "message": "cudaErrorInsufficientDriver"}}}}
Path(sys.argv[2]).write_text(json.dumps(response))
'''


@pytest.fixture
def gpu_env(monkeypatch):
    """Allow the (fake) worker to start. The fake never touches a GPU."""
    monkeypatch.delenv("ATALLA_CPU_ONLY", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", sys.executable)


def fake_worker(tmp_path, mode="ok"):
    path = tmp_path / f"fake_{mode}.py"
    path.write_text(FAKE.format(paths=[p for p in sys.path if p], mode=mode))
    return path


def frame():
    return pl.DataFrame({"id": [1, 1, 2, 3, 3, 4], "group": ["a", "a", "b", "c", "c", "d"], "n": [5, 5, 1, 9, 9, 7]})


def test_cpu_only_mode_never_starts_a_subprocess(monkeypatch):
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", sys.executable)

    def boom(*args, **kwargs):
        raise AssertionError("a subprocess was started in CPU-only mode")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(EngineUnavailableError, match="CPU-only"):
        rapids.RapidsWorker().request("probe")
    assert registry(smoke_test=True)["rapids_worker"]["status"] == "DISABLED"


def test_unconfigured_or_relative_interpreter_is_refused(gpu_env, monkeypatch):
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", "python3")
    with pytest.raises(EngineUnavailableError, match="absolute"):
        rapids.RapidsWorker().request("probe")
    monkeypatch.delenv("ATALLA_RAPIDS_PYTHON")
    assert registry()["rapids_worker"]["status"] == "NOT_INSTALLED"
    with pytest.raises(EngineUnavailableError, match="does not exist"):
        rapids.RapidsWorker(python="/nonexistent/python").request("probe")


def test_valid_response_gives_the_cpu_equivalent_result_and_evidence(gpu_env, tmp_path):
    worker = rapids.RapidsWorker(worker_path=fake_worker(tmp_path))
    (kept, dropped), extra = rapids.dedupe_exact(frame(), ["id", "group"], worker)
    expected = frame().filter(frame().select(pl.struct(["id", "group"]).is_first_distinct()).to_series())
    assert kept.equals(expected) and dropped.height == 2
    evidence = extra["rapids"]
    assert evidence["synchronized"] is True and evidence["device"]["name"].startswith("FAKE")
    assert evidence["worker_sha256"] == rapids.worker_sha256(worker.worker_path)
    assert len(evidence["input_sha256"]) == 64 and worker.runs[-1]["status"] == "ok"
    (kept, dropped), _ = rapids.filter_rows(frame(), "n", "gt", 5, worker)
    assert kept["n"].to_list() == [9, 9, 7]


@pytest.mark.parametrize("mode,pattern", [
    ("corrupt", "no valid response"), ("none", "no valid response"), ("wrong_id", "request_id"),
    ("cpu_backend", "backend is not cudf-gpu"), ("unsynchronized", "not synchronized"),
    ("wrong_input_echo", "input hash echo"), ("bad_hash", "output hash mismatch"),
    ("short_mask", "wrong schema or length"), ("escape", "unexpected output path"),
])
def test_untrustworthy_responses_are_rejected(gpu_env, tmp_path, mode, pattern):
    worker = rapids.RapidsWorker(worker_path=fake_worker(tmp_path, mode))
    with pytest.raises(ExecutionError, match=pattern):
        rapids.dedupe_exact(frame(), ["id", "group"], worker)
    assert worker.runs[-1]["status"] != "ok"


def test_timeout_is_reported_and_leaves_no_pass(gpu_env, tmp_path):
    worker = rapids.RapidsWorker(timeout=1, worker_path=fake_worker(tmp_path, "timeout"))
    with pytest.raises(ExecutionError, match="timed out"):
        rapids.dedupe_exact(frame(), ["id"], worker)
    assert worker.runs[-1]["status"] == "timeout"


def test_driver_error_is_classified_not_hidden(gpu_env, tmp_path):
    worker = rapids.RapidsWorker(worker_path=fake_worker(tmp_path, "driver"))
    with pytest.raises(EngineUnavailableError, match="INSUFFICIENT_DRIVER"):
        worker.probe()
    assert worker.runs[-1]["error_code"] == "INSUFFICIENT_DRIVER"


def test_unsupported_dtypes_and_operations_are_rejected_before_any_worker_call(gpu_env, tmp_path):
    worker = rapids.RapidsWorker(worker_path=fake_worker(tmp_path, "timeout"))  # would hang if it were called
    floats = pl.DataFrame({"x": [0.0, -0.0, float("nan")]})
    with pytest.raises(EngineUnavailableError, match="dtype"):
        rapids.dedupe_exact(floats, ["x"], worker)
    with pytest.raises(EngineUnavailableError, match="does not support"):
        rapids.filter_rows(frame(), "n", "regex", "a", worker)
    assert worker.runs == []


def test_worker_never_leaks_parent_environment(gpu_env, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/secret/path")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secretsecretsecret")
    env = rapids.RapidsWorker()._environment()
    assert "PYTHONPATH" not in env and "GITHUB_TOKEN" not in env and "LD_LIBRARY_PATH" not in env


def test_real_worker_reports_a_diagnosable_error_without_rapids(tmp_path):
    """The shipped worker, run for real in a CPU interpreter that has no RAPIDS, fails with a stable code."""
    (tmp_path / "request.json").write_text(json.dumps({"protocol": rapids.PROTOCOL, "request_id": "r1", "op": "probe"}))
    done = subprocess.run([sys.executable, "-I", str(rapids_worker.__file__), str(tmp_path / "request.json"),
                           str(tmp_path / "response.json"), str(tmp_path)], capture_output=True, text=True,
                          env={"PATH": "/usr/bin"}, cwd=tmp_path, timeout=60)
    response = json.loads((tmp_path / "response.json").read_text())
    assert done.returncode == 3 and response["status"] == "error" and response["request_id"] == "r1"
    assert response["error"]["code"] in {"IMPORT_ERROR", "NVML_MISSING"}


def test_real_worker_refuses_unknown_operations_and_bad_protocol(tmp_path):
    for body, code in (({"protocol": rapids.PROTOCOL, "request_id": "a", "op": "os_system"}, "UNSUPPORTED_OPERATION"),
                       ({"protocol": "other/1", "request_id": "b", "op": "probe"}, "PROTOCOL_MISMATCH")):
        (tmp_path / "request.json").write_text(json.dumps(body))
        subprocess.run([sys.executable, "-I", str(rapids_worker.__file__), str(tmp_path / "request.json"),
                        str(tmp_path / "response.json"), str(tmp_path)], capture_output=True, timeout=60,
                       env={"PATH": "/usr/bin"}, cwd=tmp_path)
        assert json.loads((tmp_path / "response.json").read_text())["error"]["code"] == code


def test_real_worker_path_confinement(tmp_path):
    for bad in ("../x", "/etc/passwd"):
        with pytest.raises(rapids_worker.WorkerError):
            rapids_worker.inside(tmp_path.resolve(), bad, False)
    (tmp_path / "real").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(rapids_worker.WorkerError):
        rapids_worker.inside(tmp_path.resolve(), "link", True)


def test_worker_module_imports_only_the_standard_library():
    import ast

    tree = ast.parse(open(rapids_worker.__file__).read())
    top = {n.names[0].name.split(".")[0] for n in tree.body if isinstance(n, ast.Import)}
    top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= set(sys.stdlib_module_names), top


# --- pipeline integration -------------------------------------------------------------------------------
def run_pipeline(tmp_path, monkeypatch, mode, fallback):
    monkeypatch.setattr(rapids, "WORKER_PATH", fake_worker(tmp_path, mode))
    (tmp_path / "t.csv").write_text("id,group,score\n1,a,1\n1,a,1\n2,b,2\n3,c,\n3,c,\n")
    from conftest import spec_for

    spec = spec_for(("dd", "dedupe_exact", {"columns": ["id", "group"]}),
                    engine={"preference": "gpu", "allow_cpu_fallback": fallback})
    from atalla.core import executor

    return executor.execute(spec, tmp_path)


def test_pipeline_records_the_worker_backend_and_mixes_cpu_steps(gpu_env, tmp_path, monkeypatch):
    # `load` has no GPU implementation, so mixed execution needs allow_cpu_fallback (existing contract)
    result = run_pipeline(tmp_path, monkeypatch, "ok", fallback=True)
    step = [m for m in result["history"] if m["op"] == "dedupe_exact"][0]
    assert step["backend"] == "rapids-worker-gpu" and step["rapids"]["synchronized"] is True
    assert step["duplicates"] == 2 and step["rows_out"] == 3
    assert [m["backend"] for m in result["history"] if m["op"] == "load"] == ["polars-cpu"]


def test_strict_gpu_selection_fails_loudly_when_the_worker_is_unusable(gpu_env, tmp_path, monkeypatch):
    from atalla.engines.selection import Selector

    monkeypatch.setattr(rapids, "WORKER_PATH", fake_worker(tmp_path, "driver"))
    with pytest.raises(EngineUnavailableError, match="RAPIDS worker unavailable"):
        Selector("gpu", False).choose("dedupe_exact", 10)
    assert Selector("gpu", True).choose("dedupe_exact", 10)[0] == "polars-cpu"
    assert Selector("cpu", False).choose("dedupe_exact", 10) == ("polars-cpu", None)


def test_worker_failure_at_run_time_falls_back_honestly(gpu_env, tmp_path, monkeypatch):
    result = run_pipeline(tmp_path, monkeypatch, "driver_on_input", fallback=True)
    step = [m for m in result["history"] if m["op"] == "dedupe_exact"][0]
    assert step["backend"] == "polars-cpu" and "INSUFFICIENT_DRIVER" in step["fallback_reason"]
    assert step["duplicates"] == 2 and "rapids" not in step
    assert any("ran on CPU" in w for w in result["warnings"])


def test_a_rejected_worker_response_never_falls_back_to_the_cpu(gpu_env, tmp_path, monkeypatch):
    with pytest.raises(ExecutionError, match="output hash mismatch"):
        run_pipeline(tmp_path, monkeypatch, "bad_hash", fallback=True)
