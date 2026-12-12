"""Parent-side client of the isolated RAPIDS worker (see ``rapids_worker.py``).

The RAPIDS interpreter is named explicitly by ``ATALLA_RAPIDS_PYTHON`` (an absolute path to a Python that
has RAPIDS installed, for example the first-cell venv of the molab notebooks). Nothing is imported into
this process. CPU-only mode never starts a worker. A response is trusted only after its protocol, request
id, operation, input hash, backend, synchronization flag and output hash all check out.
"""

import hashlib
import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

import polars as pl

from ..config import cpu_only
from ..exceptions import EngineUnavailableError, ExecutionError
from ..transforms.tabular import ROW_ID

PROTOCOL = "atalla.rapids-worker/1"
WORKER_PATH = Path(__file__).with_name("rapids_worker.py")
SUPPORTED = {"filter", "dedupe_exact"}
SAFE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
GPU_DEDUPE_DTYPES = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                     pl.String, pl.Boolean, pl.Date)
GPU_FILTER_DTYPES = GPU_DEDUPE_DTYPES + (pl.Float32, pl.Float64)


def worker_sha256(path: Path | str | None = None) -> str:
    return hashlib.sha256(Path(path or WORKER_PATH).read_bytes()).hexdigest()


def configured_python() -> Path | None:
    raw = os.environ.get("ATALLA_RAPIDS_PYTHON")
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else None


class RapidsWorker:
    """Run allowlisted operations in the RAPIDS interpreter, one subprocess per request."""

    def __init__(self, python: Path | str | None = None, timeout: float = 300.0, worker_path: Path | str | None = None):
        self.python = Path(python) if python else configured_python()
        self.timeout, self.worker_path = float(timeout), Path(worker_path or WORKER_PATH)
        self.runs: list[dict] = []  # sanitized record of every request, for evidence

    # --- availability -------------------------------------------------------------------------------
    def check_usable(self) -> None:
        if cpu_only():
            raise EngineUnavailableError("CPU-only mode is set; the RAPIDS worker is never started")
        if self.python is None or not self.python.is_absolute():
            raise EngineUnavailableError("ATALLA_RAPIDS_PYTHON is not set to an absolute interpreter path")
        if not self.python.is_file():
            raise EngineUnavailableError("the configured RAPIDS interpreter does not exist")

    def _environment(self) -> dict:
        return {key: os.environ[key] for key in SAFE_ENV if key in os.environ}

    # --- protocol -------------------------------------------------------------------------------------
    def request(self, op: str, params: dict | None = None, frame: pl.DataFrame | None = None,
                expect_mask_rows: int | None = None) -> dict:
        """Send one request. Returns the validated response; raises ExecutionError/EngineUnavailableError."""
        self.check_usable()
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
                body["output"] = {"path": "mask.parquet"}
            (workdir / "request.json").write_text(json.dumps(body))
            record = {"request_id": request_id, "op": op, "worker_sha256": worker_sha256(self.worker_path),
                      "input_sha256": input_sha, "status": "not_run", "error_code": None}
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
            if frame is not None and op in SUPPORTED:
                response["mask"] = self._read_mask(workdir, response, frame.height, record)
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
        if response.get("backend") != "cudf-gpu":
            problems.append("backend is not cudf-gpu")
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

    # --- capability probe ----------------------------------------------------------------------------
    def probe(self) -> dict:
        return self.request("probe")


def _evidence(worker: RapidsWorker, response: dict) -> dict:
    record = worker.runs[-1]
    return {"rapids": {key: record.get(key) for key in ("request_id", "worker_sha256", "input_sha256")}
            | {"device": response["device"], "versions": response["versions"], "seconds": response.get("seconds"),
               "synchronized": True}}


def dedupe_exact(frame: pl.DataFrame, columns, worker: RapidsWorker):
    """First occurrence per key on the GPU. Float keys are refused (NaN / -0.0 equality is not validated)."""
    subset = columns or [c for c in frame.columns if c != ROW_ID]
    missing = [c for c in subset if c not in frame.columns]
    if missing:
        raise ExecutionError(f"unknown columns: {missing}")
    bad = [c for c in subset if frame.schema[c] not in GPU_DEDUPE_DTYPES]
    if bad:
        raise EngineUnavailableError(
            f"GPU dedupe_exact does not support the dtype of {bad} (float, nested and temporal-with-time "
            f"equality is not validated on the GPU)")
    response = worker.request("dedupe_exact", {"columns": list(subset)}, frame.select(subset))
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
