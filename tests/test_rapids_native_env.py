"""Same-environment worker (``ATALLA_RAPIDS_PYTHON=current``), the CuPy-only operations and capability routing.

NOTHING HERE RUNS ON A GPU. Where the real worker code is executed, NumPy stands in for CuPy (the array code is
written against the common NumPy/CuPy API) and a fake worker script stands in for the GPU process. They prove
the algorithm, the protocol and the routing; GPU behavior is validated only by the founder's molab run.
"""

import datetime
import random
import sys
import types

import numpy as np
import polars as pl
import pytest

from atalla.core import executor
from atalla.engines import rapids, rapids_worker
from atalla.exceptions import EngineUnavailableError, ExecutionError

# ---------------------------------------------------------------------------------------------------------
# ATALLA_RAPIDS_PYTHON=current
# ---------------------------------------------------------------------------------------------------------


def test_current_means_the_interpreter_running_this_process(monkeypatch):
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", "current")
    assert rapids.configured_python().resolve() == __import__("pathlib").Path(sys.executable).resolve()


@pytest.mark.parametrize("raw", ["python", "python3.13", "./venv/bin/python", "CURRENT", "same"])
def test_only_current_or_an_absolute_path_is_accepted(monkeypatch, raw):
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", raw)
    assert rapids.configured_python() is None or rapids.configured_python().is_absolute()
    assert rapids.configured_python() is None


def test_cpu_only_mode_still_wins_over_current(monkeypatch):
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", "current")
    monkeypatch.setenv("ATALLA_CPU_ONLY", "1")
    with pytest.raises(EngineUnavailableError, match="CPU-only"):
        rapids.RapidsWorker().check_usable()


# ---------------------------------------------------------------------------------------------------------
# the CuPy-only exact dedupe: the real array code with NumPy as the array module
# ---------------------------------------------------------------------------------------------------------
WORDS = ["a", "b", "", "ab", "ba", "Ünï", "ключ", "你好", "á", "á", "aaaa", "aaab", None]


def mask_and_reference(frame, columns):
    host = rapids_worker.arrow_key_columns(frame.to_arrow(), columns)
    got = rapids_worker.dedupe_first_mask(np, host, frame.height)
    return got, frame.select(pl.struct(columns).is_first_distinct()).to_series().to_numpy()


@pytest.mark.parametrize("rows", [1, 2, 7, 300, 4000])
def test_cupy_dedupe_algorithm_equals_polars_first_distinct(rows):
    random.seed(rows)
    frame = pl.DataFrame({"x": [random.choice([1, 2, 3, None, 2**40, -5]) for _ in range(rows)],
                          "s": [random.choice(WORDS) for _ in range(rows)],
                          "b": [random.choice([True, False, None]) for _ in range(rows)]})
    for columns in (["x"], ["s"], ["x", "s"], ["s", "b"], ["x", "s", "b"]):
        got, reference = mask_and_reference(frame, columns)
        assert (got == reference).all(), columns


def test_code_point_exactness_dates_unsigned_and_all_null():
    frame = pl.DataFrame({"s": ["á", "á", "á"]})  # NFD vs NFC are different keys; the repeated NFD is a duplicate
    assert mask_and_reference(frame, ["s"])[0].tolist() == [True, True, False]
    frame = pl.DataFrame({"d": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 1), None, None],
                          "u": pl.Series([2**63 + 5, 2**63 + 5, 1, 1], dtype=pl.UInt64)})
    got, reference = mask_and_reference(frame, ["d", "u"])
    assert (got == reference).all() and got.tolist() == [True, False, True, False]
    got, reference = mask_and_reference(pl.DataFrame({"s": [None, None, None]}), ["s"])
    assert (got == reference).all() and got.tolist() == [True, False, False]


def test_a_hash_collision_raises_and_never_returns_a_wrong_mask(monkeypatch):
    monkeypatch.setattr(rapids_worker, "mix64", lambda xp, values: values * 0)  # every key collides
    with pytest.raises(rapids_worker.WorkerError) as caught:
        mask_and_reference(pl.DataFrame({"s": ["a", "b", "c"]}), ["s"])
    assert caught.value.code == "HASH_COLLISION"


def test_floats_and_nested_columns_are_refused():
    with pytest.raises(rapids_worker.WorkerError, match="does not support"):
        rapids_worker.arrow_key_columns(pl.DataFrame({"f": [1.5, 2.5]}).to_arrow(), ["f"])
    with pytest.raises(rapids_worker.WorkerError, match="does not support"):
        rapids_worker.arrow_key_columns(pl.DataFrame({"l": [[1], [2]]}).to_arrow(), ["l"])


def test_long_strings_and_empty_input():
    frame = pl.DataFrame({"s": ["x" * 5000 + str(i % 3) for i in range(30)]})
    got, reference = mask_and_reference(frame, ["s"])
    assert (got == reference).all() and int(got.sum()) == 3
    assert rapids_worker.dedupe_first_mask(np, [], 0).tolist() == []


# ---------------------------------------------------------------------------------------------------------
# the real worker wiring (Arrow in/out, import policy) with a NumPy stand-in for CuPy
# ---------------------------------------------------------------------------------------------------------
def numpy_as_cupy():
    module = types.ModuleType("cupy")
    for name in ("asarray", "arange", "sum", "unique", "stack", "where", "concatenate", "ones", "zeros", "cumsum", "cumprod", "full",
                 "repeat", "nonzero", "lexsort", "bincount", "uint64"):
        setattr(module, name, getattr(np, name))
    module.asnumpy = np.asarray
    runtime = types.SimpleNamespace(
        deviceSynchronize=lambda: None, memGetInfo=lambda: (1 << 30, 2 << 30), driverGetVersion=lambda: 13020, runtimeGetVersion=lambda: 13020,
        getDeviceProperties=lambda index: {"name": b"NUMPY STAND-IN (not a GPU)"})
    module.cuda = types.SimpleNamespace(runtime=runtime, Device=lambda index: types.SimpleNamespace(compute_capability="0"))
    return module


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", numpy_as_cupy())
    monkeypatch.delitem(sys.modules, "cudf", raising=False)


def send(tmp_path, op, params, frame=None, output=None):
    import hashlib

    request = {"protocol": rapids.PROTOCOL, "request_id": "r1", "op": op, "params": params}
    if frame is not None:
        frame.write_parquet(tmp_path / "input.parquet")
        request["input"] = {"path": "input.parquet", "sha256": hashlib.sha256((tmp_path / "input.parquet").read_bytes()).hexdigest(),
                            "rows": frame.height}
    if output:
        request["output"] = {"path": output}
    return rapids_worker.handle(request, tmp_path.resolve())


def test_dedupe_exact_cupy_needs_no_cudf_and_labels_itself_cupy(stand_in, tmp_path):
    frame = pl.DataFrame({"t": ["a", "b", "a", None, None, "ü", "ü"]})
    response = send(tmp_path, "dedupe_exact_cupy", {"columns": ["t"]}, frame, "mask.parquet")
    assert response["backend"] == "cupy-gpu" and response["synchronized"] is True
    assert response["result"]["kept"] == 4
    assert pl.read_parquet(tmp_path / "mask.parquet")["keep"].to_list() == [True, True, False, True, False, True, False]


def test_probe_reports_what_is_available_and_never_fails_on_absence(stand_in, tmp_path):
    response = send(tmp_path, "probe", {"components": ["cupy"], "detect": ["cudf", "cuvs"]})
    assert response["backend"] == "rapids-diagnostic-gpu"
    result = response["result"]
    assert result["available"]["cupy"] is True and result["available"]["cudf"] is False and result["available"]["cuvs"] is False
    assert set(result["unavailable"]) == {"cudf", "cuvs"}


def test_a_required_component_that_is_missing_fails_the_probe(stand_in, tmp_path):
    with pytest.raises(rapids_worker.WorkerError) as caught:
        send(tmp_path, "probe", {"components": ["cupy", "cuvs"]})
    assert caught.value.code == "CUVS_NOT_INSTALLED"


def test_a_cudf_operation_without_cudf_is_a_clear_import_error(stand_in, tmp_path):
    with pytest.raises(rapids_worker.WorkerError) as caught:
        send(tmp_path, "profile", {"text_columns": []}, pl.DataFrame({"a": [1]}))
    assert caught.value.code == "IMPORT_ERROR"


def test_the_client_and_the_worker_agree_on_the_new_labels_and_operations():
    for op in rapids.OPERATIONS | {"probe"}:
        assert rapids.backend_for(op) == rapids_worker.backend_for(op)
    assert "dedupe_exact_cupy" in rapids.OPERATIONS and "dedupe_exact_cupy" in rapids_worker.OPERATIONS
    assert rapids_worker.backend_for("dedupe_exact_cupy") == "cupy-gpu"
    assert rapids.MAX_JACCARD_ROWS == rapids_worker.MAX_JACCARD_ROWS


# ---------------------------------------------------------------------------------------------------------
# capability routing through the executor (fake worker = protocol only)
# ---------------------------------------------------------------------------------------------------------
FAKE = '''
import hashlib, json, sys
from pathlib import Path
sys.path[:0] = {paths!r}
import polars as pl
from atalla.engines import rapids
MODE = {mode!r}
request = json.loads(Path(sys.argv[1]).read_text())
workdir = Path(sys.argv[3])
op = request["op"]
response = {{"protocol": "atalla.rapids-worker/1", "worker_version": "fake", "request_id": request["request_id"], "status": "ok",
            "op": op, "backend": rapids.backend_for(op), "synchronized": True,
            "device": {{"name": "FAKE GPU (protocol test)", "compute_capability": "120", "driver_version": 13020, "runtime_version": 13020}},
            "versions": {{}}, "seconds": 0.01}}
if MODE == "mislabel" and op == "dedupe_exact_cupy":
    response["backend"] = "cudf-gpu"
if op == "probe":
    response["result"] = {{"available": {{"cupy": True, "cudf": MODE == "with_cudf", "cuvs": False}}}}
if "input" in request:
    response["input_sha256"] = request["input"]["sha256"]
    frame = pl.read_parquet(workdir / request["input"]["path"])
    if op in ("dedupe_exact", "dedupe_exact_cupy"):
        keep = frame.select(pl.struct(frame.columns).is_first_distinct()).to_series()
        pl.DataFrame({{"keep": keep}}).write_parquet(workdir / "mask.parquet")
        response["output"] = {{"path": "mask.parquet", "sha256": hashlib.sha256((workdir / "mask.parquet").read_bytes()).hexdigest(), "rows": keep.len()}}
Path(sys.argv[2]).write_text(json.dumps(response))
'''


@pytest.fixture
def gpu_env(monkeypatch):
    monkeypatch.delenv("ATALLA_CPU_ONLY", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", "current")


def run(tmp_path, monkeypatch, mode, nodes, fallback=True):
    from conftest import spec_for

    path = tmp_path / f"fake_{mode}.py"
    path.write_text(FAKE.format(paths=[p for p in sys.path if p], mode=mode))
    monkeypatch.setattr(rapids, "WORKER_PATH", path)
    (tmp_path / "t.csv").write_text("id,group,score,msg\n1,a,1,x\n1,a,1,x\n2,b,2, \n3,c,3,y\n4,a,4,z\n")
    return executor.execute(spec_for(*nodes, engine={"preference": "gpu", "allow_cpu_fallback": fallback}), tmp_path)


def test_without_cudf_the_pipeline_dedupes_on_cupy_and_runs_the_rest_on_the_cpu_saying_why(gpu_env, tmp_path, monkeypatch):
    nodes = [("d", "dedupe_exact", {"columns": ["id", "group"]}), ("p", "profile", {})]
    result = run(tmp_path, monkeypatch, "cupy_only", nodes)
    steps = {m["op"]: m for m in result["history"]}
    assert steps["dedupe_exact"]["backend"] == "rapids-worker-gpu"
    assert steps["dedupe_exact"]["rapids"]["backend"] == "cupy-gpu"
    assert steps["dedupe_exact"]["rapids"]["same_interpreter"] is True
    assert steps["profile"]["backend"] == "polars-cpu" and "cudf" in steps["profile"]["fallback_reason"]
    assert "rapids" not in steps["profile"]


def test_with_cudf_the_dedupe_uses_the_cudf_operation(gpu_env, tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, "with_cudf", [("d", "dedupe_exact", {"columns": ["id", "group"]})])
    assert result["history"][-1]["rapids"]["backend"] == "cudf-gpu"


def test_strict_gpu_without_cudf_refuses_instead_of_pretending(gpu_env, tmp_path, monkeypatch):
    from atalla.engines.selection import Selector

    path = tmp_path / "fake_cupy_only.py"
    path.write_text(FAKE.format(paths=[p for p in sys.path if p], mode="cupy_only"))
    monkeypatch.setattr(rapids, "WORKER_PATH", path)
    selector = Selector("gpu", False)
    with pytest.raises(EngineUnavailableError, match="profile needs cudf"):
        selector.choose("profile", 5)
    assert selector.choose("dedupe_exact", 5) == ("rapids-worker-gpu", None)  # CuPy-only path is available


def test_a_cupy_dedupe_response_labelled_cudf_is_rejected(gpu_env, tmp_path, monkeypatch):
    with pytest.raises(ExecutionError, match="backend is not cupy-gpu"):
        run(tmp_path, monkeypatch, "mislabel", [("d", "dedupe_exact", {"columns": ["id", "group"]})])
