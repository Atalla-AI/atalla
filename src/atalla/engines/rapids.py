"""Parent-side client of the RAPIDS worker process (see ``rapids_worker.py``).

The interpreter is named explicitly by ``ATALLA_RAPIDS_PYTHON``: an absolute path to a Python that has the GPU
libraries (a separate environment, for example the first-cell venv of notebook 09) or the word ``current``,
the interpreter this process runs in (the molab-native design: GPU wheels were added to the notebook's own
environment by pip). Either way the work runs in a fresh worker PROCESS and nothing GPU-related is imported
into this one. CPU-only mode never starts a worker. A response is trusted only after its protocol, request
id, operation, input hash, backend, synchronization flag and output hash all check out.
"""

import hashlib
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from ..config import cpu_only
from ..exceptions import EngineUnavailableError, ExecutionError
from ..transforms.tabular import ROW_ID

PROTOCOL = "atalla.rapids-worker/1"
WORKER_PATH = Path(__file__).with_name("rapids_worker.py")
SUPPORTED = {"filter", "dedupe_exact", "profile", "aggregate"}  # executor operations (pipeline steps)
# What each executor step needs inside the worker. dedupe_exact also has a CuPy-only path (backend cupy-gpu).
NEEDS = {"filter": ("cudf",), "dedupe_exact": ("cudf", "cupy"), "profile": ("cudf",), "aggregate": ("cudf",)}
OPERATIONS = SUPPORTED | {"dedupe_exact_cupy", "jaccard_pairs", "cuvs_search", "probe", "diag_cudf_polars", "diag_dask_cudf", "diag_rmm", "diag_cupy_reduce", "diag_pylibraft", "diag_cuvs_distance", "diag_nvforest",
              "diag_raft_dask", "diag_cucim", "analytics_synthetic",
                          "diag_cuml_kmeans", "diag_cugraph_pagerank"}  # worker API (SDK functions, not pipeline steps)
SAFE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
GPU_DEDUPE_DTYPES = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                     pl.String, pl.Boolean, pl.Date)
GPU_FILTER_DTYPES = GPU_DEDUPE_DTYPES + (pl.Float32, pl.Float64)


def backend_for(operation: str) -> str:
    """Expected backend label per operation (kept identical in rapids_worker.py)."""
    if operation == "cuvs_search":
        return "cuvs-gpu"
    if operation in ("jaccard_pairs", "dedupe_exact_cupy"):
        return "cupy-gpu"
    return "rapids-diagnostic-gpu" if operation.startswith("diag_") or operation == "probe" else "cudf-gpu"


def worker_sha256(path: Path | str | None = None) -> str:
    return hashlib.sha256(Path(path or WORKER_PATH).read_bytes()).hexdigest()


def configured_python() -> Path | None:
    """The worker interpreter: an absolute path, or ``current`` (this interpreter). Anything else is refused."""
    raw = os.environ.get("ATALLA_RAPIDS_PYTHON")
    if not raw:
        return None
    if raw == "current":
        return Path(sys.executable) if sys.executable else None
    path = Path(raw)
    return path if path.is_absolute() else None


def checked_overlay(raw: Path | str | None) -> Path | None:
    """A ``pip/uv install --target`` folder the worker puts first on its import path (RAPIDS beside an untouched platform).
    It is code that will run, so it must be an absolute directory that only its owner can write to."""
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() or not path.is_dir():
        raise EngineUnavailableError("ATALLA_RAPIDS_OVERLAY must be an absolute path to an existing directory")
    if path.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise EngineUnavailableError("ATALLA_RAPIDS_OVERLAY is writable by group or others; refusing to import from it (chmod go-w)")
    return path


class RapidsWorker:
    """Run allowlisted operations in the RAPIDS interpreter, one subprocess per request."""

    def __init__(self, python: Path | str | None = None, timeout: float = 300.0, worker_path: Path | str | None = None,
                 overlay: Path | str | None = None, extra_overlays: tuple[Path | str, ...] = ()):
        self.overlay = overlay or os.environ.get("ATALLA_RAPIDS_OVERLAY")
        self.extra_overlays = tuple(extra_overlays)   # further `--target` folders (e.g. an optional package kept out of the qualified overlay)
        self.python = Path(python) if python else configured_python()
        self.timeout, self.worker_path = float(timeout), Path(worker_path or WORKER_PATH)
        self.runs: list[dict] = []  # sanitized record of every request, for evidence
        self.capabilities: dict | None = None  # set by probe(): {"cupy": True, "cudf": False, ...}

    # --- availability -------------------------------------------------------------------------------
    def check_usable(self) -> None:
        if cpu_only():
            raise EngineUnavailableError("CPU-only mode is set; the RAPIDS worker is never started")
        if self.python is None or not self.python.is_absolute():
            raise EngineUnavailableError("ATALLA_RAPIDS_PYTHON is not set to 'current' or an absolute interpreter path")
        if not self.python.is_file():
            raise EngineUnavailableError("the configured RAPIDS interpreter does not exist")

    def _environment(self) -> dict:
        return {key: os.environ[key] for key in SAFE_ENV if key in os.environ}

    # --- protocol -------------------------------------------------------------------------------------
    def request(self, op: str, params: dict | None = None, frame: pl.DataFrame | None = None,
                frame2: pl.DataFrame | None = None, output: str | None = None) -> dict:
        """Send one request. ``output`` is None, "mask" (one boolean per input row) or "table" (result.parquet).

        Returns the validated response; raises ExecutionError/EngineUnavailableError."""
        if output is None and op in {"filter", "dedupe_exact", "dedupe_exact_cupy"}:
            output = "mask"
        self.check_usable()
        overlay = checked_overlay(self.overlay)
        request_id = secrets.token_hex(8)
        with tempfile.TemporaryDirectory(prefix="atalla-rapids-") as raw:
            workdir = Path(raw).resolve()
            body = {"protocol": PROTOCOL, "request_id": request_id, "op": op, "params": params or {}}
            input_sha = None
            if frame is not None:
                (workdir / "input.parquet").parent.mkdir(exist_ok=True)
                frame.write_parquet(workdir / "input.parquet")
                input_sha = hashlib.sha256((workdir / "input.parquet").read_bytes()).hexdigest()
                body["input"] = {"path": "input.parquet", "sha256": input_sha, "rows": frame.height,
                                 "columns": frame.columns}
                if frame2 is not None:
                    frame2.write_parquet(workdir / "input2.parquet")
                    body["input2"] = {"path": "input2.parquet", "rows": frame2.height, "columns": frame2.columns,
                                      "sha256": hashlib.sha256((workdir / "input2.parquet").read_bytes()).hexdigest()}
            if overlay:
                body["overlay"] = str(overlay)   # the worker runs with -I, which ignores PYTHONPATH: the folder is named explicitly
            if self.extra_overlays:
                body["extra_overlays"] = [str(checked_overlay(extra)) for extra in self.extra_overlays]
            if output:
                body["output"] = {"path": "mask.parquet" if output == "mask" else "result.parquet"}
            (workdir / "request.json").write_text(json.dumps(body))
            record = {"request_id": request_id, "op": op, "worker_sha256": worker_sha256(self.worker_path),
                      "input_sha256": input_sha, "status": "not_run", "error_code": None, "overlay": overlay is not None,
                      "same_interpreter": Path(self.python).resolve() == Path(sys.executable).resolve() if sys.executable else None}
            self.runs.append(record)
            try:
                done = subprocess.run(
                    [str(self.python), "-I", str(self.worker_path), str(workdir / "request.json"),
                     str(workdir / "response.json"), str(workdir)],
                    capture_output=True, text=True, timeout=self.timeout, env=self._environment(),
                    cwd=str(workdir), check=False, shell=False)
            except subprocess.TimeoutExpired:
                record.update(status="timeout", error_code="TIMEOUT")
                raise ExecutionError(f"RAPIDS worker timed out after {self.timeout:g}s") from None
            except OSError as error:
                record.update(status="not_started", error_code="WORKER_NOT_STARTED")
                raise EngineUnavailableError(f"RAPIDS worker could not start: {type(error).__name__}") from None
            response = self._read_response(workdir / "response.json", record)
            if response.get("status") != "ok":
                error = response.get("error") or {}
                record.update(status="error", error_code=error.get("code", "UNKNOWN"))
                raise EngineUnavailableError(
                    f"RAPIDS worker {op} failed: {error.get('code', 'UNKNOWN')}: {error.get('message', '')[:200]}"
                    f" (exit {done.returncode})")
            self._validate(response, request_id, op, input_sha, record)
            if output == "mask":
                response["mask"] = self._read_mask(workdir, response, frame.height, record)
            elif output == "table":
                response["table"] = self._read_table(workdir, response, record)
            record.update(status="ok", backend=response["backend"], device=response["device"],
                          seconds=response.get("seconds"), versions=response.get("versions"))
            return response

    def _read_response(self, path: Path, record: dict) -> dict:
        try:
            text = path.read_text()
            if len(text) > 1_000_000:
                raise ValueError("response too large")
            response = json.loads(text)
            if not isinstance(response, dict):
                raise ValueError("response is not an object")
            return response
        except (OSError, ValueError) as error:
            record.update(status="corrupt_response", error_code="CORRUPT_RESPONSE")
            raise ExecutionError(f"RAPIDS worker produced no valid response ({type(error).__name__})") from None

    def _validate(self, response: dict, request_id: str, op: str, input_sha: str | None, record: dict) -> None:
        problems = []
        if response.get("protocol") != PROTOCOL:
            problems.append("protocol")
        if response.get("request_id") != request_id:
            problems.append("request_id")
        if response.get("op") != op:
            problems.append("op")
        if response.get("backend") != backend_for(op):
            problems.append(f"backend is not {backend_for(op)}")
        if response.get("synchronized") is not True:
            problems.append("GPU was not synchronized")
        if not isinstance(response.get("device"), dict) or not response["device"].get("name"):
            problems.append("device")
        if input_sha is not None and response.get("input_sha256") != input_sha:
            problems.append("input hash echo")
        if problems:
            record.update(status="rejected_response", error_code="RESPONSE_REJECTED")
            raise ExecutionError("RAPIDS worker response rejected: " + ", ".join(problems))

    def _read_mask(self, workdir: Path, response: dict, rows: int, record: dict) -> pl.Series:
        output = response.get("output") or {}
        name = output.get("path")
        if name != "mask.parquet":
            raise ExecutionError("RAPIDS worker response rejected: unexpected output path")
        path = workdir / name
        if path.is_symlink() or not path.is_file() or workdir not in path.resolve().parents:
            raise ExecutionError("RAPIDS worker response rejected: output is not a regular file in the work folder")
        if hashlib.sha256(path.read_bytes()).hexdigest() != output.get("sha256"):
            record.update(status="rejected_response", error_code="OUTPUT_HASH_MISMATCH")
            raise ExecutionError("RAPIDS worker response rejected: output hash mismatch")
        mask = pl.read_parquet(path)
        if mask.columns != ["keep"] or mask.height != rows or mask.schema["keep"] != pl.Boolean or mask["keep"].null_count():
            record.update(status="rejected_response", error_code="OUTPUT_SCHEMA_MISMATCH")
            raise ExecutionError("RAPIDS worker response rejected: mask has the wrong schema or length")
        return mask["keep"]

    def _read_table(self, workdir: Path, response: dict, record: dict) -> pl.DataFrame:
        output = response.get("output") or {}
        if output.get("path") != "result.parquet":
            raise ExecutionError("RAPIDS worker response rejected: unexpected output path")
        path = workdir / "result.parquet"
        if path.is_symlink() or not path.is_file() or workdir not in path.resolve().parents:
            raise ExecutionError("RAPIDS worker response rejected: output is not a regular file in the work folder")
        if hashlib.sha256(path.read_bytes()).hexdigest() != output.get("sha256"):
            record.update(status="rejected_response", error_code="OUTPUT_HASH_MISMATCH")
            raise ExecutionError("RAPIDS worker response rejected: output hash mismatch")
        table = pl.read_parquet(path)
        if table.height != output.get("rows"):
            record.update(status="rejected_response", error_code="OUTPUT_SCHEMA_MISMATCH")
            raise ExecutionError("RAPIDS worker response rejected: result row count differs from the response")
        return table

    # --- capability probe ----------------------------------------------------------------------------
    def probe(self, components: tuple[str, ...] = ("cupy",), detect: tuple[str, ...] = ("cudf", "cuvs")) -> dict:
        """Smoke-test ``components`` (all must pass) and detect ``detect`` (reported, never fatal)."""
        response = self.request("probe", {"components": list(components), "detect": list(detect)})
        self.capabilities = dict(response.get("result", {}).get("available") or {})
        return response


def _evidence(worker: RapidsWorker, response: dict) -> dict:
    record = worker.runs[-1]
    return {"rapids": {key: record.get(key) for key in ("request_id", "worker_sha256", "input_sha256", "same_interpreter")}
            | {"backend": response.get("backend")}
            | {"device": response["device"], "versions": response["versions"], "seconds": response.get("seconds"),
               "synchronized": True}}


def supports(op: str, worker: RapidsWorker) -> tuple[bool, str | None]:
    """Can this worker run the executor step ``op``? Needs a successful probe(); says why not."""
    caps = worker.capabilities
    if caps is None:
        return False, "the worker has not been probed"
    if not caps.get("cupy"):
        return False, "CuPy is not usable in the worker environment"
    if op == "dedupe_exact":
        return True, None  # cuDF when installed, otherwise the CuPy-only implementation
    needs = [c for c in NEEDS.get(op, ()) if c != "cupy"]
    missing = [c for c in needs if not caps.get(c)]
    return (not missing), (f"{op} needs {', '.join(missing)}, which is not installed in the worker environment" if missing else None)


def dedupe_exact(frame: pl.DataFrame, columns, worker: RapidsWorker, engine: str = "auto"):
    """First occurrence per key on the GPU. Float keys are refused (NaN / -0.0 equality is not validated).

    ``engine``: "cudf", "cupy" (no cuDF needed; the backend label of the evidence is then cupy-gpu) or "auto" (cuDF when
    the probe found it, otherwise CuPy)."""
    subset = columns or [c for c in frame.columns if c != ROW_ID]
    missing = [c for c in subset if c not in frame.columns]
    if missing:
        raise ExecutionError(f"unknown columns: {missing}")
    bad = [c for c in subset if frame.schema[c] not in GPU_DEDUPE_DTYPES]
    if bad:
        raise EngineUnavailableError(
            f"GPU dedupe_exact does not support the dtype of {bad} (float, nested and temporal-with-time "
            f"equality is not validated on the GPU)")
    if engine not in ("auto", "cudf", "cupy"):
        raise ExecutionError(f"unknown dedupe engine {engine!r}")
    use_cupy = engine == "cupy" or (engine == "auto" and worker.capabilities is not None and not worker.capabilities.get("cudf"))
    response = worker.request("dedupe_exact_cupy" if use_cupy else "dedupe_exact", {"columns": list(subset)}, frame.select(subset))
    keep = response["mask"]
    return (frame.filter(keep), frame.filter(~keep)), _evidence(worker, response)


def filter_rows(frame: pl.DataFrame, column: str, op: str, value, worker: RapidsWorker):
    if column not in frame.columns:
        raise ExecutionError(f"unknown column {column!r}")
    if frame.schema[column] not in GPU_FILTER_DTYPES:
        raise EngineUnavailableError(f"GPU filter does not support the dtype of {column!r}")
    if op not in {"eq", "ne", "gt", "ge", "lt", "le", "not_null", "is_null"}:
        raise EngineUnavailableError(f"GPU filter does not support {op!r}")
    response = worker.request("filter", {"column": column, "op": op, "value": value}, frame.select(column))
    keep = response["mask"]
    return (frame.filter(keep), frame.filter(~keep)), _evidence(worker, response)


# --- profile: CPU profile cross-verified on the GPU ----------------------------------------------------------
def verify_profile(frame: pl.DataFrame, cpu_profile: dict, worker: RapidsWorker):
    """Compare the fields the GPU can reproduce exactly with the CPU profile; return evidence.

    GPU-verified: row count, null counts of non-float columns, blank counts of string columns and (only when
    no column is float) exact duplicate rows. Everything else in the profile (min/max/mean, distinct counts,
    top values, lengths) stays CPU-computed and is labelled as such. A disagreement is an ExecutionError."""
    unsupported = [c for c, t in frame.schema.items() if t not in GPU_FILTER_DTYPES]
    if unsupported:
        raise EngineUnavailableError(f"GPU profile does not support the dtype of {unsupported}")
    floats = [c for c, t in frame.schema.items() if t in (pl.Float32, pl.Float64)]
    text = [c for c, t in frame.schema.items() if t == pl.String]
    response = worker.request("profile", {"text_columns": text}, frame)
    got = response["result"]
    stats = {c["name"]: c for c in cpu_profile["column_stats"]}
    problems = []
    if got.get("rows") != cpu_profile["rows"]:
        problems.append("rows")
    fields = ["rows"]
    for column in frame.columns:
        if column not in floats:
            fields.append(f"nulls:{column}")
            if got["nulls"].get(column) != stats[column]["nulls"]:
                problems.append(f"nulls:{column}")
    for column in text:
        fields.append(f"blank:{column}")
        if got["blank"].get(column) != stats[column].get("blank"):
            problems.append(f"blank:{column}")
    if not floats:
        fields.append("duplicate_rows")
        if got.get("duplicate_rows") != cpu_profile["duplicate_rows"]:
            problems.append("duplicate_rows")
    if problems:
        raise ExecutionError(f"GPU profile disagrees with the CPU profile on {problems}")
    extra = _evidence(worker, response)
    extra["rapids"]["gpu_verified_fields"] = fields
    extra["rapids"]["cpu_only_fields"] = ["min/max/mean/std", "distinct", "top_values", "lengths", "nan/inf counts"]
    if floats:
        extra["rapids"]["cpu_only_fields"] += [f"nulls:{c}" for c in floats] + ["duplicate_rows (float columns present)"]
    return extra


# --- aggregate -----------------------------------------------------------------------------------------------
GPU_AGG = {"count", "min", "max", "n_unique", "sum"}
INTEGERS = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)


def aggregate(frame: pl.DataFrame, group_by: list[str], aggregations: list[dict], worker: RapidsWorker):
    """Group-by on the GPU with the CPU contract (first-appearance order, CPU dtypes). Refuses what is not exact."""
    for column in group_by:
        if column not in frame.columns:
            raise ExecutionError(f"unknown column {column!r}")
        if frame.schema[column] not in GPU_DEDUPE_DTYPES:
            raise EngineUnavailableError(f"GPU aggregate does not support grouping by the dtype of {column!r}")
    plan, wanted = [], {}
    for item in aggregations:
        function, column = item["function"], item.get("column")
        if function not in GPU_AGG:
            raise EngineUnavailableError(f"GPU aggregate does not support {function!r} (float mean/median/sum order differs)")
        if function != "count":
            if column not in frame.columns:
                raise ExecutionError(f"unknown column {column!r}")
            dtype = frame.schema[column]
            if function == "sum" and dtype not in INTEGERS:
                raise EngineUnavailableError("GPU sum is limited to integer columns (float addition order differs)")
            if dtype not in GPU_DEDUPE_DTYPES:
                raise EngineUnavailableError(f"GPU aggregate does not support the dtype of {column!r}")
        alias = item.get("alias") or ("count" if function == "count" else f"{column}_{function}")
        plan.append({"function": function, "column": column, "alias": alias})
        wanted[alias] = (function, column)
    needed = list(dict.fromkeys(group_by + [a["column"] for a in plan if a["column"]]))
    response = worker.request("aggregate", {"group_by": list(group_by), "aggregations": plan},
                              frame.select(needed), output="table")
    table = response["table"]
    if table.columns != list(group_by) + [a["alias"] for a in plan]:
        raise ExecutionError("RAPIDS worker response rejected: aggregate columns differ from the request")
    casts = {}
    for alias, (function, column) in wanted.items():
        casts[alias] = pl.UInt32 if function in ("count", "n_unique") else (pl.Int64 if function == "sum" else frame.schema[column])
    for column in group_by:
        casts[column] = frame.schema[column]
    try:
        table = table.cast(casts, strict=True)
    except pl.exceptions.PolarsError as error:
        raise ExecutionError(f"RAPIDS worker response rejected: aggregate dtypes ({type(error).__name__})") from None
    return table, _evidence(worker, response)


# --- bounded lexical Jaccard on the GPU --------------------------------------------------------------------
MAX_JACCARD_ROWS = 20000  # mirrors rapids_worker.MAX_JACCARD_ROWS


def shingles(text, size: int = 3) -> set[int]:
    """Word shingles hashed to signed 64-bit ints (blake2b), the same tokenization as the notebook references."""
    import re

    words = re.findall(r"\w+", (text or "").lower())
    if not words:
        return set()
    grams = {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little", signed=True) for g in grams}


def jaccard_pairs_cpu(texts: list, threshold_num: int, threshold_den: int) -> list[tuple[int, int]]:
    """Exact all-pairs reference with integer arithmetic (shared*den >= num*union)."""
    sets = [shingles(t) for t in texts]
    pairs = []
    for a in range(len(sets)):
        if not sets[a]:
            continue
        for b in range(a + 1, len(sets)):
            if sets[b]:
                shared = len(sets[a] & sets[b])
                union = len(sets[a]) + len(sets[b]) - shared
                if shared * threshold_den >= threshold_num * union:
                    pairs.append((a, b))
    return pairs


def jaccard_pairs(texts: list, threshold_num: int, threshold_den: int, worker: RapidsWorker):
    """GPU exact Jaccard pairs (i<j) at threshold num/den; returns (pairs, evidence). Rows are capped."""
    if not 0 < len(texts) <= MAX_JACCARD_ROWS:
        raise EngineUnavailableError(f"GPU Jaccard is bounded to 1..{MAX_JACCARD_ROWS} rows")
    if not 0 < threshold_num <= threshold_den:
        raise ExecutionError("threshold must satisfy 0 < num/den <= 1")
    rows, hashes = [], []
    for index, text in enumerate(texts):
        for value in shingles(text):
            rows.append(index)
            hashes.append(value)
    if not rows:
        return [], {}
    table = pl.DataFrame({"row": pl.Series(rows, dtype=pl.Int32), "h": pl.Series(hashes, dtype=pl.Int64)})
    response = worker.request("jaccard_pairs", {"rows": len(texts), "threshold_num": threshold_num,
                                                "threshold_den": threshold_den}, table, output="table")
    result = response["table"]
    if result.columns != ["i", "j", "shared", "union"] or (result.height and (result["i"] >= result["j"]).any()):
        raise ExecutionError("RAPIDS worker response rejected: malformed Jaccard pair table")
    if result.height and ((result["i"] < 0).any() or (result["j"] >= len(texts)).any()):
        raise ExecutionError("RAPIDS worker response rejected: pair index out of range")
    if result.height and (result["shared"] * threshold_den < threshold_num * result["union"]).any():
        raise ExecutionError("RAPIDS worker response rejected: a returned pair is below the threshold")
    return list(zip(result["i"].to_list(), result["j"].to_list())), _evidence(worker, response)


# --- cuVS top-k search -------------------------------------------------------------------------------------
def _reference_scores(base, queries, metric):
    import numpy as np

    base64, queries64 = base.astype("float64"), queries.astype("float64")
    if metric == "sqeuclidean":
        return ((queries64 ** 2).sum(1)[:, None] - 2 * queries64 @ base64.T + (base64 ** 2).sum(1)[None, :]).clip(min=0)
    return queries64 @ base64.T


def cuvs_search(base, queries, k: int, metric: str, worker: RapidsWorker, tolerance: float = 1e-3):
    """Top-k search through the isolated cuVS interpreter, compared with an exact float64 NumPy reference.

    ``base`` and ``queries`` are float32 NumPy arrays. A GPU neighbor is accepted when its TRUE distance does not
    exceed the true k-th best by more than ``tolerance`` (ties and float32 rounding), distances must agree with
    the reference within ``tolerance``, and recall@k against the reference set is reported."""
    import numpy as np

    base, queries = np.ascontiguousarray(base, dtype="float32"), np.ascontiguousarray(queries, dtype="float32")
    if base.ndim != 2 or queries.ndim != 2 or base.shape[1] != queries.shape[1] or not np.isfinite(base).all() or not np.isfinite(queries).all():
        raise ExecutionError("vectors must be finite 2-D float arrays with equal dimensions")
    if metric not in ("sqeuclidean", "inner_product") or not 0 < k <= min(base.shape[0], 1024):
        raise EngineUnavailableError("unsupported metric or k")
    dimensions = base.shape[1]
    names = [f"v{n}" for n in range(dimensions)]
    to_frame = lambda a: pl.DataFrame({n: a[:, i] for i, n in enumerate(names)})
    response = worker.request("cuvs_search", {"k": k, "metric": metric, "dimensions": dimensions},
                              to_frame(base), to_frame(queries), output="table")
    table = response["table"].sort(["q", "rank"])
    if table.height != queries.shape[0] * k or table["neighbor"].min() < 0 or table["neighbor"].max() >= base.shape[0]:
        raise ExecutionError("RAPIDS worker response rejected: cuVS result shape or neighbor index is invalid")
    neighbors = table["neighbor"].to_numpy().reshape(-1, k)
    distances = table["distance"].to_numpy().reshape(-1, k)
    truth = _reference_scores(base, queries, metric)
    order = np.argsort(truth if metric == "sqeuclidean" else -truth, axis=1, kind="stable")[:, :k]
    best = np.take_along_axis(truth, order, axis=1)
    got_true = np.take_along_axis(truth, neighbors, axis=1)
    scale = np.maximum(np.abs(best[:, -1:]), 1.0)
    within = (got_true <= best[:, -1:] + tolerance * scale) if metric == "sqeuclidean" else (got_true >= best[:, -1:] - tolerance * scale)
    distance_error = float(np.max(np.abs(distances - got_true) / np.maximum(np.abs(got_true), 1.0)))
    recall = float(np.mean([len(set(neighbors[q]) & set(order[q])) / k for q in range(neighbors.shape[0])]))
    unique_rows = all(len(set(row)) == k for row in neighbors)
    ok = bool(within.all()) and distance_error <= tolerance and unique_rows
    return {"ok": ok, "recall_at_k": recall, "max_relative_distance_error": distance_error, "all_neighbors_within_tolerance": bool(within.all()),
            "unique_neighbors_per_query": unique_rows, "queries": int(queries.shape[0]), "k": k, "metric": metric,
            "neighbors": neighbors, "distances": distances}, _evidence(worker, response)


# --- diagnostics (not pipeline steps) ---------------------------------------------------------------------
def diagnostic(name: str, params: dict, worker: RapidsWorker, frame: pl.DataFrame | None = None) -> dict:
    """Run one allowlisted diagnostic (cuDF-Polars, Dask-cuDF, RMM, cuML KMeans, cuGraph PageRank, CuPy, pylibraft, cuVS distance, nvforest,
    raft-dask, cuCIM). Each compares its GPU result with a CPU reference inside the worker and fails closed on a mismatch."""
    if f"diag_{name}" not in OPERATIONS:
        raise EngineUnavailableError(f"unknown diagnostic {name!r}")
    response = worker.request(f"diag_{name}", params, frame)
    return {"result": response["result"], **_evidence(worker, response)}


def synthetic_analytics(worker: RapidsWorker, rows: int = 20_000, seed: int = 42) -> dict:
    """Synthetic transaction analytics on the GPU (group-by sums, de-duplication, Parquet round trip), checked against a NumPy reference in
    the worker. Nothing is read from the caller; the result carries the digest of the generated input."""
    response = worker.request("analytics_synthetic", {"rows": int(rows), "seed": int(seed)})
    return {"result": response["result"], **_evidence(worker, response)}
