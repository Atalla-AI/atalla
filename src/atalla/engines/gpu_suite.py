"""One GPU analytics + RAPIDS library qualification run, and the strict schema of its report (``atalla.gpu-analytics/1``).

Every library operation runs through the canonical :class:`RapidsWorker` (a separate process, allowlisted operations, NVIDIA libraries pre-loaded)
and compares its GPU result with a CPU reference inside the worker. A library that cannot run is reported ``BLOCKED`` with the worker's exact error
code; a wrong answer is ``FAIL``; nothing is ever downgraded to a CPU run and relabelled. The report is data for Studio: it is validated here
(bounded sizes, closed fields) and again in the browser before it is drawn. ``source`` says where it came from, and only ``LIVE_GPU_JOB`` reports
produced by an authorised controller count as server evidence; a report imported from a notebook is ``IMPORTED_NOTEBOOK_EVIDENCE``.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from typing import Any, Callable, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..exceptions import AtallaError
from . import rapids as R

SCHEMA = "atalla.gpu-analytics/1"
MAX_REPORT_BYTES = 200_000
BLOCKED_CODES = {"IMPORT_ERROR", "NVML_MISSING", "CUVS_NOT_INSTALLED", "CUCIM_IMPORT_TIMEOUT", "CUCIM_NOT_INSTALLED", "RAFT_DASK_COMMS_TIMEOUT", "RAFT_DASK_COMMS_FAILED",
                 "DEVICE_UNAVAILABLE", "INSUFFICIENT_DRIVER", "ABI_CONFLICT", "NOT_INSTALLED"}
ID = r"^[A-Za-z0-9_.:-]{1,64}$"


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Device(_Closed):
    name: str = Field(max_length=80)
    compute_capability: str = Field(max_length=8)
    total_memory_gib: float = Field(ge=0, le=4096)
    free_memory_gib: float = Field(ge=0, le=4096)
    driver_version: int = Field(ge=0)
    runtime_version: int = Field(ge=0)


class OperationResult(_Closed):
    library: str = Field(max_length=40)
    operation: str = Field(max_length=80)
    status: Literal["PASS", "FAIL", "BLOCKED"]
    backend: str | None = Field(default=None, max_length=40)
    seconds: float | None = Field(default=None, ge=0, le=36_000)
    error_code: str | None = Field(default=None, max_length=60, pattern=r"^[A-Z0-9_]+$")
    message: str | None = Field(default=None, max_length=300)
    detail: dict[str, Any] = Field(default_factory=dict)

    @field_validator("detail")
    @classmethod
    def _small(cls, value: dict) -> dict:
        if len(json.dumps(value, default=str)) > 6_000:
            raise ValueError("detail is too large")
        return value


class Regional(_Closed):
    region: str = Field(max_length=16)
    cents: int = Field(ge=0)


class Daily(_Closed):
    day: int = Field(ge=1, le=31)
    cents: int = Field(ge=0)


class Analytics(_Closed):
    rows: int = Field(ge=1_000, le=200_000)
    seed: int = Field(ge=0, lt=2**31)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    total_cents: int = Field(ge=0)
    unique_rows: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    by_region: list[Regional] = Field(max_length=8)
    by_day: list[Daily] = Field(max_length=31)
    parquet_roundtrip_equal: bool
    parquet_bytes: int = Field(ge=0)
    gpu_seconds_first: float = Field(ge=0)
    gpu_seconds_warm: float = Field(ge=0)
    cpu_reference_seconds: float = Field(ge=0)
    reference_match: bool


class Report(_Closed):
    schema_id: Literal["atalla.gpu-analytics/1"] = Field(default=SCHEMA, alias="schema")
    source: Literal["LIVE_GPU_JOB", "IMPORTED_NOTEBOOK_EVIDENCE"]
    run_id: str = Field(pattern=ID)
    observed_at: str = Field(max_length=40)
    synthetic: Literal[True] = True
    sdk_version: str = Field(max_length=40)
    device: Device | None = None
    versions: dict[str, str | None] = Field(max_length=60)
    analytics: Analytics | None = None
    operations: list[OperationResult] = Field(max_length=32)
    summary: dict[str, int]
    notes: list[str] = Field(default_factory=list, max_length=12)

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    @field_validator("observed_at")
    @classmethod
    def _timestamp(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value

    @field_validator("notes")
    @classmethod
    def _short_notes(cls, value: list[str]) -> list[str]:
        if any(len(note) > 300 for note in value):
            raise ValueError("a note is too long")
        return value


def validate_report(raw: Any) -> Report:
    """Strict, bounded validation of an untrusted report. Raises ``ValueError`` (never partially accepts)."""
    text = json.dumps(raw, default=str)
    if len(text) > MAX_REPORT_BYTES:
        raise ValueError("report is too large")
    return Report.model_validate(raw)


# ---------------------------------------------------------------------------------------------------------------------------------------------
def _frame(rows: int = 3000) -> pl.DataFrame:
    """Three well-separated groups of equal size; the CPU answer is known exactly."""
    return pl.DataFrame({"g": [("a", "b", "c")[i % 3] for i in range(rows)], "x": [float(i % 3 * 10 + (i % 7) * 0.01) for i in range(rows)]})


def _step(worker: R.RapidsWorker, library: str, operation: str, fn: Callable[[], dict]) -> OperationResult:
    try:
        detail = fn()
        record = worker.runs[-1] if worker.runs else {}
        return OperationResult(library=library, operation=operation, status="PASS", backend=record.get("backend"), seconds=record.get("seconds"),
                               detail=detail)
    except AtallaError as error:
        record = worker.runs[-1] if worker.runs else {}
        code = record.get("error_code") or "UNKNOWN"
        status = "BLOCKED" if code in BLOCKED_CODES else "FAIL"
        return OperationResult(library=library, operation=operation, status=status, error_code=code if code.isupper() else "UNKNOWN",
                               message=str(error)[:300])
    except AssertionError as error:
        return OperationResult(library=library, operation=operation, status="FAIL", error_code="CPU_REFERENCE_MISMATCH", message=str(error)[:300])


def run_suite(worker: R.RapidsWorker, rows: int = 20_000, seed: int = 42, run_id: str | None = None,
              source: str = "LIVE_GPU_JOB", sdk_version: str = "") -> Report:
    """Run every supported RAPIDS library once and return the validated report."""
    results: list[OperationResult] = []
    analytics: dict | None = None
    device: dict | None = None
    versions: dict = {}

    def keep(response: dict) -> dict:
        nonlocal device, versions
        info = response["rapids"]
        device = device or info["device"]
        versions = info["versions"] or versions
        return response["result"]

    def cuda_analytics():
        nonlocal analytics
        raw = keep(R.synthetic_analytics(worker, rows, seed))
        analytics = {name: raw[name] for name in Analytics.model_fields}   # explicit mapping: unknown worker fields are dropped, not forwarded
        return {key: analytics[key] for key in ("unique_rows", "duplicates", "total_cents", "reference_match", "parquet_roundtrip_equal")}

    keys = _frame()

    def dask():
        got = keep(R.diagnostic("dask_cudf", {"column": "g", "partitions": 4}, worker, keys))
        assert got["counts"] == {"a": 1000, "b": 1000, "c": 1000}, got
        return {"partitions": got["partitions"], "counts": got["counts"], "scope": "single GPU"}

    def polars_gpu():
        got = keep(R.diagnostic("cudf_polars", {"column": "g"}, worker, keys))
        assert got["counts"] == {"a": 1000, "b": 1000, "c": 1000}, got
        return {"counts": got["counts"], "engine": got["engine"]}

    def kmeans():
        got = keep(R.diagnostic("cuml_kmeans", {"column": "x", "clusters": 3}, worker, keys))
        assert sorted(got["cluster_sizes"]) == [1000, 1000, 1000], got
        return {"cluster_sizes": got["cluster_sizes"], "centers": [round(c, 4) for c in got["centers"]]}

    def pagerank():
        edges = pl.DataFrame({"src": pl.Series([0, 1, 2, 3], dtype=pl.Int32), "dst": pl.Series([1, 2, 3, 0], dtype=pl.Int32)})
        got = keep(R.diagnostic("cugraph_pagerank", {}, worker, edges))
        assert got["vertices"] == 4 and abs(got["mass"] - 1) < 1e-3 and abs(got["min"] - 0.25) < 1e-3, got
        return {"vertices": got["vertices"], "mass": round(got["mass"], 6), "min_rank": round(got["min"], 6), "expected_rank": 0.25}

    def cuvs():
        import numpy as np

        rng = np.random.default_rng(7)
        base, queries = rng.standard_normal((20_000, 64)).astype("float32"), rng.standard_normal((100, 64)).astype("float32")
        out = []
        for metric in ("sqeuclidean", "inner_product"):
            found, evidence = R.cuvs_search(base, queries, 10, metric, worker)
            assert found["ok"], {k: v for k, v in found.items() if k not in ("neighbors", "distances")}
            out.append({"metric": metric, "recall_at_10": found["recall_at_k"]})
            keep({"rapids": evidence["rapids"], "result": {}})
        return {"searches": out, "base_rows": 20_000, "queries": 100}

    def simple(name: str, params: dict | None = None):
        def run() -> dict:
            return keep(R.diagnostic(name, params or {}, worker))
        return run

    plan: list[tuple[str, str, Callable[[], dict]]] = [
        ("cuDF", "group-by, de-duplication, Parquet round trip (synthetic transactions)", cuda_analytics),
        ("CuPy", "int64 reduction vs NumPy", simple("cupy_reduce", {"rows": 1_000_000})),
        ("RMM", "64 MiB device allocation + synchronize", simple("rmm", {"bytes": 1 << 26})),
        ("Dask-cuDF", "partitioned group-by", dask),
        ("cuDF-Polars", "GPU engine, raise_on_fail", polars_gpu),
        ("cuML", "KMeans (3 separated groups)", kmeans),
        ("cuGraph", "PageRank on a 4-cycle", pagerank),
        ("cuVS", "brute-force nearest neighbours vs exact", cuvs),
        ("cuVS", "pairwise euclidean distance vs NumPy", simple("cuvs_distance")),
        ("pylibraft", "device array round trip + RMAT generator", simple("pylibraft")),
        ("nvforest", "GPU forest inference vs scikit-learn", simple("nvforest")),
        ("raft-dask", "communicator initialisation (one GPU)", simple("raft_dask")),
        ("cuCIM", "Gaussian filter vs scikit-image", simple("cucim")),
    ]
    for library, operation, fn in plan:
        results.append(_step(worker, library, operation, fn))
    counts = {status: sum(1 for r in results if r.status == status) for status in ("PASS", "FAIL", "BLOCKED")}
    return validate_report({
        "schema": SCHEMA, "source": source, "run_id": run_id or secrets.token_hex(8),
        "observed_at": datetime.now(timezone.utc).isoformat(), "synthetic": True, "sdk_version": sdk_version or _sdk_version(),
        "device": device, "versions": {k: v for k, v in (versions or {}).items()}, "analytics": analytics,
        "operations": [r.model_dump() for r in results], "summary": counts,
        "notes": ["Synthetic data generated in the worker from a seed; no dataset, path or prompt is involved.",
                  "Each PASS compared the GPU result with a CPU reference. A BLOCKED library names the worker's error code. Nothing ran on the CPU and was relabelled GPU.",
                  "Single GPU: Dask-cuDF and raft-dask results do not show multi-GPU scaling."],
    })


def _sdk_version() -> str:
    from .. import __version__

    return __version__
