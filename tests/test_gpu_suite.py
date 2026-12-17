"""The GPU analytics report: strict schema, honest statuses (PASS/FAIL/BLOCKED), no CPU relabelling. A fake worker stands in; CPU only."""
import copy
import json

import pytest

from atalla.engines import gpu_suite as S, rapids as R
from atalla.exceptions import EngineUnavailableError

DEVICE = {"name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "compute_capability": "120", "total_memory_gib": 94.97,
          "free_memory_gib": 94.0, "driver_version": 13020, "runtime_version": 13020}
SYNTH = {"synthetic": True, "rows": 20_000, "seed": 42, "input_sha256": "a" * 64, "unique_rows": 20_000, "duplicates": 0, "total_cents": 1_000_000,
         "by_region": [{"region": r, "cents": 250_000} for r in ("North", "South", "East", "West")],
         "by_day": [{"day": d, "cents": 1} for d in range(1, 31)], "parquet_roundtrip_equal": True, "parquet_bytes": 10,
         "gpu_seconds_first": 1.5, "gpu_seconds_warm": 0.01, "cpu_reference_seconds": 0.02, "reference_match": True, "note": "x"}


class FakeWorker:
    def __init__(self, blocked=(), wrong=()):
        self.runs, self.blocked, self.wrong = [], set(blocked), set(wrong)


def patch(monkeypatch, worker):
    def evidence(op, result):
        worker.runs.append({"op": op, "backend": "rapids-diagnostic-gpu", "seconds": 0.1, "error_code": None})
        return {"result": result, "rapids": {"device": DEVICE, "versions": {"cudf-cu13": "26.12.0", "numpy": "2.4.6"}, "seconds": 0.1}}

    def fail(op, code):
        worker.runs.append({"op": op, "error_code": code})
        raise EngineUnavailableError(f"{op} failed: {code}")

    def diagnostic(name, params, w, frame=None):
        if name in worker.blocked:
            fail(name, "CUCIM_IMPORT_TIMEOUT" if name == "cucim" else "RAFT_DASK_COMMS_TIMEOUT")
        results = {"dask_cudf": {"counts": {"a": 1000, "b": 1000, "c": 1000}, "partitions": 4},
                   "cudf_polars": {"counts": {"a": 1000, "b": 1000, "c": 1000}, "engine": "polars.GPUEngine(raise_on_fail=True)"},
                   "cuml_kmeans": {"cluster_sizes": [1000, 2000] if name in worker.wrong else [1000, 1000, 1000], "centers": [0.0, 10.0, 20.0]},
                   "cugraph_pagerank": {"vertices": 4, "mass": 1.0, "min": 0.25}}
        return evidence(name, results.get(name, {"ok": True}))

    monkeypatch.setattr(S.R, "synthetic_analytics", lambda w, rows, seed: evidence("analytics_synthetic", SYNTH | {"rows": rows, "seed": seed}))
    monkeypatch.setattr(S.R, "diagnostic", diagnostic)
    monkeypatch.setattr(S.R, "cuvs_search", lambda *a, **k: ({"ok": True, "recall_at_k": 1.0}, evidence("cuvs_search", {})))


def test_report_validates_and_blocked_libraries_keep_their_exact_code(monkeypatch):
    worker = FakeWorker(blocked={"cucim", "raft_dask"})
    patch(monkeypatch, worker)
    report = S.run_suite(worker, rows=20_000, seed=42, sdk_version="test")
    by_name = {(o.library): o for o in report.operations}
    assert by_name["cuCIM"].status == "BLOCKED" and by_name["cuCIM"].error_code == "CUCIM_IMPORT_TIMEOUT"
    assert by_name["raft-dask"].status == "BLOCKED" and by_name["raft-dask"].error_code == "RAFT_DASK_COMMS_TIMEOUT"
    assert report.summary == {"PASS": 11, "FAIL": 0, "BLOCKED": 2}
    assert report.device and report.device.compute_capability == "120" and report.analytics and report.analytics.reference_match
    assert report.source == "LIVE_GPU_JOB" and report.synthetic is True


def test_a_wrong_gpu_answer_is_a_failure_never_a_pass(monkeypatch):
    worker = FakeWorker(wrong={"cuml_kmeans"})
    patch(monkeypatch, worker)
    report = S.run_suite(worker)
    kmeans = next(o for o in report.operations if o.library == "cuML")
    assert kmeans.status == "FAIL" and kmeans.error_code == "CPU_REFERENCE_MISMATCH"
    assert report.summary["FAIL"] == 1


def good() -> dict:
    return json.loads(S.run_suite(*(lambda w: (w,))(FakeWorker()), sdk_version="t").model_dump_json(by_alias=True)) if False else None


@pytest.fixture
def report_dict(monkeypatch):
    worker = FakeWorker()
    patch(monkeypatch, worker)
    return json.loads(S.run_suite(worker, sdk_version="t").model_dump_json(by_alias=True))


def test_roundtrip_validates(report_dict):
    assert S.validate_report(report_dict).run_id == report_dict["run_id"]


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(synthetic=False),
    lambda r: r.update(source="SOMETHING_ELSE"),
    lambda r: r.update(extra_field=1),
    lambda r: r["analytics"].update(rows=10_000_000),
    lambda r: r["analytics"].update(input_sha256="xyz"),
    lambda r: r["analytics"]["by_region"][0].update(cents=-1),
    lambda r: r["operations"][0].update(status="MAYBE"),
    lambda r: r["operations"][0].update(detail={"x": "y" * 7000}),
    lambda r: r["operations"][0].update(error_code="lower case"),
    lambda r: r.update(observed_at="yesterday"),
    lambda r: r.update(notes=["n" * 301]),
    lambda r: r.update(operations=r["operations"] * 3),
    lambda r: r.update(run_id="has space"),
])
def test_hostile_or_oversized_reports_are_rejected(report_dict, mutate):
    bad = copy.deepcopy(report_dict)
    mutate(bad)
    with pytest.raises(ValueError):
        S.validate_report(bad)


def test_report_larger_than_the_cap_is_refused(report_dict):
    bad = copy.deepcopy(report_dict)
    bad["notes"] = ["n" * 299] * 12
    bad["versions"] = {f"p{i}": "x" * 3600 for i in range(60)}
    with pytest.raises(ValueError):
        S.validate_report(bad)
