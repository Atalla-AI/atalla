"""Protocol tests for the worker operations beyond filter/dedupe: profile, aggregate, Jaccard, cuVS, diagnostics.

A FAKE worker (pure Polars/NumPy on the CPU) stands in for the GPU. These prove request/response validation,
CPU-contract enforcement, refusals and honest fallback. They are NOT GPU validation.
"""

import hashlib
import json
import sys

import numpy as np
import polars as pl
import pytest

from atalla.core import executor
from atalla.engines import rapids, rapids_worker
from atalla.exceptions import EngineUnavailableError, ExecutionError

FAKE = '''
import hashlib, json, sys
from pathlib import Path
sys.path[:0] = {paths!r}
import numpy as np
import polars as pl
from atalla.engines import rapids
MODE = {mode!r}
request = json.loads(Path(sys.argv[1]).read_text())
workdir = Path(sys.argv[3])
op, params = request["op"], request.get("params") or {{}}
response = {{"protocol": "atalla.rapids-worker/1", "worker_version": "fake", "request_id": request["request_id"], "status": "ok",
            "op": op, "backend": rapids.backend_for(op), "synchronized": True,
            "device": {{"name": "FAKE GPU (protocol test)", "compute_capability": "120", "driver_version": 13020, "runtime_version": 13020}},
            "versions": {{}}, "seconds": 0.01}}
def table(df):
    df.write_parquet(workdir / "result.parquet")
    response["output"] = {{"path": "result.parquet", "sha256": hashlib.sha256((workdir / "result.parquet").read_bytes()).hexdigest(), "rows": df.height}}
if op == "probe":
    response["result"] = {{"available": {{"cupy": True, "cudf": True, "cuvs": MODE == "with_cuvs"}}}}
if "input" in request:
    response["input_sha256"] = request["input"]["sha256"]
    frame = pl.read_parquet(workdir / request["input"]["path"])
if op == "profile":
    nulls = {{c: frame[c].null_count() for c in frame.columns}}
    blank = {{c: int((frame[c].str.strip_chars() == "").sum() or 0) for c in params["text_columns"]}}
    dup = frame.height - frame.unique().height
    if MODE == "profile_lie":
        dup += 1
    response["result"] = {{"rows": frame.height, "duplicate_rows": dup, "nulls": nulls, "blank": blank}}
elif op == "aggregate":
    exprs = []
    for a in params["aggregations"]:
        e = pl.len() if a["function"] == "count" else getattr(pl.col(a["column"]), a["function"])()
        exprs.append(e.alias(a["alias"]))
    out = frame.group_by(params["group_by"], maintain_order=True).agg(exprs)
    out = out.with_columns([pl.col(c).cast(pl.Int64) for c in out.columns if c not in params["group_by"]])
    if MODE == "agg_columns":
        out = out.rename({{out.columns[-1]: "oops"}})
    table(out)
elif op == "jaccard_pairs":
    ours = {{}}
    texts = None
    rows = frame.group_by("row").agg(pl.col("h")).sort("row")
    sets = {{r: set(h) for r, h in rows.iter_rows()}}
    out = []
    for a in sorted(sets):
        for b in sorted(sets):
            if a < b:
                s = len(sets[a] & sets[b]); u = len(sets[a]) + len(sets[b]) - s
                if s * params["threshold_den"] >= params["threshold_num"] * u:
                    out.append((a, b, s, u))
    if MODE == "pair_below":
        out.append((0, 1, 0, 100))
    table(pl.DataFrame(out, schema=["i", "j", "shared", "union"], orient="row"))
elif op == "cuvs_search":
    q = pl.read_parquet(workdir / request["input2"]["path"])
    names = [f"v{{n}}" for n in range(params["dimensions"])]
    base, queries = frame.select(names).to_numpy().astype("float64"), q.select(names).to_numpy().astype("float64")
    d = rapids._reference_scores(base, queries, params["metric"])
    order = np.argsort(d if params["metric"] == "sqeuclidean" else -d, axis=1, kind="stable")[:, : params["k"]]
    if MODE == "cuvs_wrong":
        order = np.argsort(-d if params["metric"] == "sqeuclidean" else d, axis=1, kind="stable")[:, : params["k"]]
    dist = np.take_along_axis(d, order, axis=1)
    table(pl.DataFrame({{"q": np.repeat(np.arange(len(queries)), params["k"]), "rank": np.tile(np.arange(params["k"]), len(queries)),
                        "neighbor": order.ravel(), "distance": dist.ravel()}}))
elif op.startswith("diag_"):
    response["result"] = {{"echo": op}}
Path(sys.argv[2]).write_text(json.dumps(response))
'''


@pytest.fixture
def gpu_env(monkeypatch):
    monkeypatch.delenv("ATALLA_CPU_ONLY", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", sys.executable)


def worker(tmp_path, mode="ok"):
    path = tmp_path / f"fake_{mode}.py"
    path.write_text(FAKE.format(paths=[p for p in sys.path if p], mode=mode))
    return rapids.RapidsWorker(worker_path=path)


FRAME = pl.DataFrame({"g": ["a", "b", "a", "c", "b", "a"], "n": [1, 2, 3, 4, 5, 6], "t": ["x", " ", "y", None, "z", "x"]})


def test_aggregate_matches_the_cpu_contract_including_order_and_dtypes(gpu_env, tmp_path):
    from atalla.transforms import tabular

    aggs = [{"function": "count"}, {"function": "sum", "column": "n"}, {"function": "max", "column": "n", "alias": "top"},
            {"function": "n_unique", "column": "t"}]
    table, extra = rapids.aggregate(FRAME, ["g"], aggs, worker(tmp_path))
    cpu = tabular.aggregate(FRAME, ["g"], aggs)
    assert table.columns == cpu.columns and table["g"].to_list() == cpu["g"].to_list() == ["a", "b", "c"]
    assert table["count"].to_list() == cpu["count"].to_list() and table["n_sum"].to_list() == cpu["n_sum"].to_list()
    assert table.schema["count"] == pl.UInt32 and extra["rapids"]["synchronized"] is True and extra["rapids"]["backend"] == "cudf-gpu"


@pytest.mark.parametrize("aggs,pattern", [
    ([{"function": "mean", "column": "n"}], "does not support 'mean'"),
    ([{"function": "median", "column": "n"}], "does not support"),
])
def test_inexact_aggregations_are_refused_not_approximated(gpu_env, tmp_path, aggs, pattern):
    w = worker(tmp_path, "timeout")
    with pytest.raises(EngineUnavailableError, match=pattern):
        rapids.aggregate(FRAME, ["g"], aggs, w)
    with pytest.raises(EngineUnavailableError, match="integer"):
        rapids.aggregate(pl.DataFrame({"g": [1], "x": [1.5]}), ["g"], [{"function": "sum", "column": "x"}], w)
    with pytest.raises(EngineUnavailableError, match="grouping"):
        rapids.aggregate(pl.DataFrame({"g": [1.5], "x": [1]}), ["g"], [{"function": "count"}], w)
    assert w.runs == []


def test_aggregate_response_columns_are_checked(gpu_env, tmp_path):
    with pytest.raises(ExecutionError, match="aggregate columns differ"):
        rapids.aggregate(FRAME, ["g"], [{"function": "count"}], worker(tmp_path, "agg_columns"))


def test_profile_is_cross_verified_field_by_field(gpu_env, tmp_path):
    from atalla.datasets import profiling

    frame = FRAME.drop("n")
    cpu = profiling.profile(frame)
    extra = rapids.verify_profile(frame, cpu, worker(tmp_path))
    assert "duplicate_rows" in extra["rapids"]["gpu_verified_fields"] and "top_values" in " ".join(extra["rapids"]["cpu_only_fields"])
    with pytest.raises(ExecutionError, match="disagrees"):
        rapids.verify_profile(frame, cpu, worker(tmp_path, "profile_lie"))


def test_profile_with_float_columns_never_claims_float_fields(gpu_env, tmp_path):
    from atalla.datasets import profiling

    frame = pl.DataFrame({"x": [1.0, float("nan"), None], "k": [1, 2, 2]})
    extra = rapids.verify_profile(frame, profiling.profile(frame), worker(tmp_path))
    fields = extra["rapids"]["gpu_verified_fields"]
    assert "nulls:x" not in fields and "duplicate_rows" not in fields and "nulls:k" in fields
    assert any("float" in item or "nulls:x" == item for item in extra["rapids"]["cpu_only_fields"])


def test_jaccard_matches_the_exact_cpu_reference_and_rejects_bad_pairs(gpu_env, tmp_path):
    texts = ["the quick brown fox jumps over", "the quick brown fox jumps over again", "completely different words here now", "", None,
             "the quick brown fox jumps over"]
    expected = rapids.jaccard_pairs_cpu(texts, 4, 5)
    assert expected  # the fixture really has near duplicates
    pairs, extra = rapids.jaccard_pairs(texts, 4, 5, worker(tmp_path))
    assert pairs == expected and extra["rapids"]["synchronized"] is True
    with pytest.raises(ExecutionError, match="below the threshold"):
        rapids.jaccard_pairs(texts, 4, 5, worker(tmp_path, "pair_below"))
    with pytest.raises(EngineUnavailableError, match="bounded"):
        rapids.jaccard_pairs(["x"] * (rapids.MAX_JACCARD_ROWS + 1), 4, 5, worker(tmp_path))
    with pytest.raises(ExecutionError, match="threshold"):
        rapids.jaccard_pairs(texts, 6, 5, worker(tmp_path))


def test_cuvs_search_is_checked_against_the_float64_reference(gpu_env, tmp_path):
    rng = np.random.default_rng(7)
    base = rng.normal(size=(60, 5)).astype("float32")
    queries = base[:6] + 0.01
    for metric in ("sqeuclidean", "inner_product"):
        report, _ = rapids.cuvs_search(base, queries, 4, metric, worker(tmp_path))
        assert report["ok"] and report["recall_at_k"] == 1.0 and report["unique_neighbors_per_query"]
    bad, _ = rapids.cuvs_search(base, queries, 4, "sqeuclidean", worker(tmp_path, "cuvs_wrong"))
    assert not bad["ok"] and bad["recall_at_k"] < 1.0  # a wrong answer is caught, not accepted


def test_cuvs_search_validates_inputs_before_calling_the_worker(gpu_env, tmp_path):
    w = worker(tmp_path, "timeout")
    good = np.zeros((4, 3), dtype="float32")
    for args in ((good, np.full((1, 3), np.nan, dtype="float32"), 1, "sqeuclidean"), (good, np.zeros((1, 2), dtype="float32"), 1, "sqeuclidean")):
        with pytest.raises(ExecutionError):
            rapids.cuvs_search(*args, w)
    for args in ((good, good, 1, "cosine"), (good, good, 9, "sqeuclidean")):
        with pytest.raises(EngineUnavailableError):
            rapids.cuvs_search(*args, w)
    assert w.runs == []


def test_diagnostics_use_their_own_backend_label_and_unknown_ones_are_refused(gpu_env, tmp_path):
    out = rapids.diagnostic("rmm", {"bytes": 1024}, worker(tmp_path))
    assert out["result"] == {"echo": "diag_rmm"} and out["rapids"]["synchronized"] is True
    with pytest.raises(EngineUnavailableError, match="unknown diagnostic"):
        rapids.diagnostic("os_system", {}, worker(tmp_path))


def test_backend_labels_agree_between_client_and_worker():
    for op in rapids.OPERATIONS | {"probe"}:
        assert rapids.backend_for(op) == rapids_worker.backend_for(op)
    assert set(rapids.OPERATIONS) <= set(rapids_worker.OPERATIONS)


def test_worker_limits_agree_with_the_client():
    assert rapids.MAX_JACCARD_ROWS == rapids_worker.MAX_JACCARD_ROWS


# --- executor integration ----------------------------------------------------------------------------------
def run(tmp_path, monkeypatch, mode, nodes, fallback=True):
    from conftest import spec_for

    monkeypatch.setattr(rapids, "WORKER_PATH", worker(tmp_path, mode).worker_path)
    (tmp_path / "t.csv").write_text("id,group,score,msg\n1,a,1,x\n1,a,1,x\n2,b,2, \n3,c,3,y\n4,a,4,z\n")
    return executor.execute(spec_for(*nodes, engine={"preference": "gpu", "allow_cpu_fallback": fallback}), tmp_path)


def test_profile_and_aggregate_steps_run_through_the_worker_and_say_what_was_verified(gpu_env, tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, "ok", [("p", "profile", {}), ("g", "aggregate", {"group_by": ["group"],
                 "aggregations": [{"function": "count"}, {"function": "sum", "column": "id"}]})])
    steps = {m["op"]: m for m in result["history"]}
    assert steps["profile"]["backend"] == steps["aggregate"]["backend"] == "rapids-worker-gpu"
    assert steps["profile"]["rapids"]["cpu_only_fields"] and steps["aggregate"]["rows_out"] == 3


def test_float_mean_aggregate_falls_back_and_says_so_without_a_gpu_claim(gpu_env, tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, "ok", [("g", "aggregate", {"group_by": ["group"], "aggregations": [{"function": "mean", "column": "score"}]})])
    step = [m for m in result["history"] if m["op"] == "aggregate"][0]
    assert step["backend"] == "polars-cpu" and "mean" in step["fallback_reason"] and "rapids" not in step


def test_profile_disagreement_aborts_even_with_fallback(gpu_env, tmp_path, monkeypatch):
    with pytest.raises(ExecutionError, match="disagrees"):
        run(tmp_path, monkeypatch, "profile_lie", [("p", "profile", {})])


def test_strict_gpu_names_the_worker_reason_for_profile(gpu_env, tmp_path, monkeypatch):
    from atalla.engines.selection import Selector

    monkeypatch.delenv("ATALLA_RAPIDS_PYTHON")
    with pytest.raises(EngineUnavailableError, match="profile: ATALLA_RAPIDS_PYTHON is not set"):
        Selector("gpu", False).choose("profile", 5)
