"""Versioned RAPIDS worker. Runs in a SEPARATE interpreter that has RAPIDS installed.

    <rapids python> -I rapids_worker.py REQUEST.json RESPONSE.json WORKDIR

Standard library only at import time: it never imports ``atalla`` or any CPU dependency of the parent, so
the parent (Polars 2 / PyArrow 24) and the worker (for example RAPIDS 26.08 with Polars 1.x / PyArrow 23)
may have incompatible versions. GPU libraries are imported inside the operations only.

* One typed JSON request in, one typed JSON response out. No pickle, eval, shell or user code.
* Operations are an allowlist: ``probe``, ``filter``, ``dedupe_exact``, ``profile``.
* Input and output files must live inside WORKDIR (symlinks refused); the input SHA-256 is verified first.
* Row data never goes into the response. Row-level results are written as a one-column Parquet mask.
* Every GPU operation ends with a device synchronization that is recorded in the response.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

PROTOCOL = "atalla.rapids-worker/1"
WORKER_VERSION = "1"
OPERATIONS = ("probe", "filter", "dedupe_exact", "profile")
PACKAGES = ("cudf-cu13", "rmm-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "cuml-cu13",
            "cugraph-cu13", "cupy-cuda13x", "polars", "pyarrow", "numpy")
FILTER_OPS = ("eq", "ne", "gt", "ge", "lt", "le", "not_null", "is_null")


class WorkerError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def classify(error: BaseException) -> str:
    """Map a GPU-stack exception to a stable, diagnosable code."""
    text = f"{type(error).__name__}: {error}"
    if isinstance(error, ImportError):
        return "NVML_MISSING" if "nvml" in text.lower() else "IMPORT_ERROR"
    lowered = text.lower()
    if "insufficientdriver" in lowered or "driver version is insufficient" in lowered:
        return "INSUFFICIENT_DRIVER"
    if "nvml" in lowered:
        return "NVML_MISSING"
    if "nodevice" in lowered or "no cuda-capable device" in lowered or "cudaerrorno" in lowered:
        return "DEVICE_UNAVAILABLE"
    if "abi" in lowered or "undefined symbol" in lowered:
        return "ABI_CONFLICT"
    return "OPERATION_ERROR"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inside(workdir: Path, name: str, must_exist: bool) -> Path:
    candidate = Path(name)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise WorkerError("PATH_REFUSED", "paths must be relative to the work directory")
    target = workdir / candidate
    if target.is_symlink() or (must_exist and not target.is_file()):
        raise WorkerError("PATH_REFUSED", "path is missing or a symlink")
    resolved = target.resolve()
    if workdir not in resolved.parents:
        raise WorkerError("PATH_REFUSED", "path escapes the work directory")
    return resolved


def versions() -> dict:
    import importlib.metadata as metadata

    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def device(cupy) -> dict:
    properties = cupy.cuda.runtime.getDeviceProperties(0)
    name = properties["name"]
    free, total = cupy.cuda.runtime.memGetInfo()
    return {"name": name.decode() if isinstance(name, bytes) else name,
            "compute_capability": str(cupy.cuda.Device(0).compute_capability),
            "total_memory_gib": round(total / 1024**3, 2), "free_memory_gib": round(free / 1024**3, 2),
            "driver_version": cupy.cuda.runtime.driverGetVersion(),
            "runtime_version": cupy.cuda.runtime.runtimeGetVersion()}


def load(workdir: Path, request: dict, cudf):
    source = request["input"]
    path = inside(workdir, source["path"], True)
    if sha256_file(path) != source["sha256"]:
        raise WorkerError("INPUT_HASH_MISMATCH", "input file does not match the requested SHA-256")
    frame = cudf.read_parquet(str(path))
    if len(frame) != source["rows"]:
        raise WorkerError("INPUT_SHAPE_MISMATCH", "input row count differs from the request")
    return frame


def write_mask(workdir: Path, request: dict, mask) -> dict:
    """Write a boolean keep-mask (one column, same order as the input) and describe it."""
    import cudf

    target = inside(workdir, request["output"]["path"], False)
    cudf.DataFrame({"keep": mask.fillna(False).astype("bool")}).to_parquet(str(target), index=False)
    return {"path": request["output"]["path"], "sha256": sha256_file(target), "rows": int(len(mask))}


def op_probe(workdir, request, cupy, cudf):
    result = cudf.Series([1, 2, 3]).sum()
    if int(result) != 6:
        raise WorkerError("OPERATION_ERROR", "cuDF smoke sum was wrong")
    return {"result": {"smoke": "cudf.Series.sum == 6"}}


def op_filter(workdir, request, cupy, cudf):
    params = request["params"]
    operation, column, value = params["op"], params["column"], params.get("value")
    if operation not in FILTER_OPS:
        raise WorkerError("UNSUPPORTED_OPERATION", f"filter op {operation!r} is not supported")
    frame = load(workdir, request, cudf)
    series = frame[column]
    tests = {"eq": lambda: series == value, "ne": lambda: series != value, "gt": lambda: series > value,
             "ge": lambda: series >= value, "lt": lambda: series < value, "le": lambda: series <= value,
             "not_null": series.notnull, "is_null": series.isnull}
    mask = tests[operation]()
    cupy.cuda.runtime.deviceSynchronize()
    return {"output": write_mask(workdir, request, mask), "result": {"kept": int(mask.fillna(False).sum())}}


def op_dedupe_exact(workdir, request, cupy, cudf):
    params = request["params"]
    columns = params["columns"]
    if not columns:
        raise WorkerError("UNSUPPORTED_OPERATION", "dedupe_exact needs explicit columns")
    frame = load(workdir, request, cudf)
    frame["__pos"] = cupy.arange(len(frame), dtype="int64")
    first = frame.drop_duplicates(subset=columns, keep="first")["__pos"]
    mask = cudf.Series(cupy.zeros(len(frame), dtype="bool"))
    mask.iloc[first.to_cupy()] = True
    cupy.cuda.runtime.deviceSynchronize()
    return {"output": write_mask(workdir, request, mask), "result": {"kept": int(mask.sum())}}


def op_profile(workdir, request, cupy, cudf):
    params = request["params"]
    frame = load(workdir, request, cudf)
    nulls = {c: int(frame[c].isna().sum()) for c in frame.columns}
    blanks = {}
    for column in params.get("text_columns", []):
        text = frame[column]
        blanks[column] = int((text.notna() & (text.fillna("").str.strip() == "")).sum())
    result = {"rows": int(len(frame)), "duplicate_rows": int(len(frame) - len(frame.drop_duplicates())),
              "nulls": nulls, "blank": blanks}
    label = params.get("label_column")
    if label:
        counts = frame[label].value_counts().to_pandas()
        result["classes"] = {str(k): int(v) for k, v in counts.items()}
    cupy.cuda.runtime.deviceSynchronize()
    return {"result": result}


HANDLERS = {"probe": op_probe, "filter": op_filter, "dedupe_exact": op_dedupe_exact, "profile": op_profile}


def handle(request: dict, workdir: Path) -> dict:
    if request.get("protocol") != PROTOCOL:
        raise WorkerError("PROTOCOL_MISMATCH", "unsupported protocol")
    operation = request.get("op")
    if operation not in OPERATIONS:
        raise WorkerError("UNSUPPORTED_OPERATION", f"operation {operation!r} is not allowlisted")
    started = time.perf_counter()
    try:
        import cupy
        import cudf
    except ImportError as error:
        raise WorkerError(classify(error), f"{type(error).__name__}: {error}") from None
    try:
        info = device(cupy)
        outcome = HANDLERS[operation](workdir, request, cupy, cudf)
        cupy.cuda.runtime.deviceSynchronize()
    except WorkerError:
        raise
    except Exception as error:  # GPU libraries raise many types
        raise WorkerError(classify(error), f"{type(error).__name__}: {error}") from None
    return {"backend": "cudf-gpu", "device": info, "versions": versions(), "synchronized": True,
            "seconds": round(time.perf_counter() - started, 4), **outcome}


def main(argv: list[str]) -> int:
    request_path, response_path, workdir = argv[1], argv[2], Path(argv[3]).resolve()
    response = {"protocol": PROTOCOL, "worker_version": WORKER_VERSION, "request_id": None, "status": "error"}
    try:
        request = json.loads(Path(request_path).read_text())
        response["request_id"] = request.get("request_id")
        response["op"] = request.get("op")
        if request.get("input"):
            response["input_sha256"] = request["input"].get("sha256")
        response.update(handle(request, workdir), status="ok")
    except WorkerError as error:
        response["error"] = {"code": error.code, "message": str(error)[:400]}
    except Exception as error:
        response["error"] = {"code": "WORKER_FAILURE", "message": f"{type(error).__name__}: {error}"[:400]}
    Path(response_path).write_text(json.dumps(response))
    return 0 if response["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv))
