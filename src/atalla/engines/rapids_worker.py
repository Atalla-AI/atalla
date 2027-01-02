"""Versioned RAPIDS worker: a separate PROCESS, started by the SDK with ``<python> -I``.

    <python> -I rapids_worker.py REQUEST.json RESPONSE.json WORKDIR

The interpreter is either a separate environment that has RAPIDS (the historical notebook 09 design) or the
SAME environment the notebook already runs in (``ATALLA_RAPIDS_PYTHON=current``, the molab-native design): a
fresh process isolates CUDA state and crashes from the notebook kernel, and it imports GPU libraries that the
kernel has never loaded. Standard library only at import time: it never imports ``atalla``. GPU libraries and
PyArrow are imported inside the operations only, and an operation imports only what it needs: the CuPy
operations (``jaccard_pairs``, ``dedupe_exact_cupy``) and ``cuvs_search`` do not need cuDF.

* One typed JSON request in, one typed JSON response out. No pickle, eval, shell or user code.
* Operations are an allowlist (see ``OPERATIONS``).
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
WORKER_VERSION = "3"
OPERATIONS = ("probe", "filter", "dedupe_exact", "dedupe_exact_cupy", "profile", "aggregate", "jaccard_pairs", "cuvs_search",
              "diag_cudf_polars", "diag_dask_cudf", "diag_rmm", "diag_cuml_kmeans", "diag_cugraph_pagerank",
              "diag_cupy_reduce", "diag_pylibraft", "diag_cuvs_distance", "diag_nvforest", "diag_raft_dask", "diag_cucim", "analytics_synthetic")
CUDF_OPERATIONS = ("filter", "dedupe_exact", "profile", "aggregate", "diag_cudf_polars", "diag_dask_cudf", "diag_cuml_kmeans",
                   "diag_cugraph_pagerank", "analytics_synthetic")
# Operations whose native libraries need the NVIDIA wheel libraries opened (by absolute path) BEFORE anything else is imported.
PRELOAD_FIRST = ("diag_cuml_kmeans", "diag_cugraph_pagerank", "diag_pylibraft", "diag_cuvs_distance", "diag_nvforest", "diag_raft_dask", "diag_cucim")  # everything else needs CuPy (and cuVS for cuvs_search) only
MAX_DEDUPE_ROWS = 5_000_000
MAX_DEDUPE_BYTES = 64 * 1024 * 1024
MAX_JACCARD_ROWS = 20000
MAX_PAIRS = 1_000_000
MAX_VECTORS = 2_000_000
MAX_DIMENSIONS = 4096
MAX_K = 1024
MAX_RMM_BYTES = 256 * 1024 * 1024
AGG_FUNCTIONS = ("count", "min", "max", "n_unique", "sum")


def backend_for(operation: str) -> str:
    """Name of the GPU stack that really did the work (kept identical in rapids.py)."""
    if operation == "cuvs_search":
        return "cuvs-gpu"
    if operation in ("jaccard_pairs", "dedupe_exact_cupy"):
        return "cupy-gpu"
    return "rapids-diagnostic-gpu" if operation.startswith("diag_") or operation == "probe" else "cudf-gpu"


PACKAGES = ("cudf-cu13", "rmm-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "cuml-cu13", "cugraph-cu13", "cupy-cuda13x",
            "cuvs-cu13", "pylibraft-cu13", "polars", "pyarrow", "pandas", "numpy", "numba", "llvmlite", "cuda-toolkit",
            "cuda-bindings", "nvidia-nvjitlink")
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
    if "cuvs" in lowered and "no module" in lowered:
        return "CUVS_NOT_INSTALLED"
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


def load_arrow(workdir: Path, request: dict, key: str = "input"):
    """Read an input Parquet with PyArrow (hash and row count verified). Needs no cuDF."""
    import pyarrow.parquet as parquet

    source = request[key]
    path = inside(workdir, source["path"], True)
    if sha256_file(path) != source["sha256"]:
        raise WorkerError("INPUT_HASH_MISMATCH", "input file does not match the requested SHA-256")
    table = parquet.read_table(str(path))
    if table.num_rows != source["rows"]:
        raise WorkerError("INPUT_SHAPE_MISMATCH", "input row count differs from the request")
    return table


def write_arrow(workdir: Path, request: dict, columns: dict) -> dict:
    """Write host NumPy columns as the requested result Parquet and describe it."""
    import pyarrow as pa
    import pyarrow.parquet as parquet

    target = inside(workdir, request["output"]["path"], False)
    table = pa.table({name: pa.array(values) for name, values in columns.items()})
    parquet.write_table(table, str(target))
    return {"path": request["output"]["path"], "sha256": sha256_file(target), "rows": int(table.num_rows)}


def load(workdir: Path, request: dict, cudf, key: str = "input"):
    source = request[key]
    path = inside(workdir, source["path"], True)
    if sha256_file(path) != source["sha256"]:
        raise WorkerError("INPUT_HASH_MISMATCH", "input file does not match the requested SHA-256")
    frame = cudf.read_parquet(str(path))
    if len(frame) != source["rows"]:
        raise WorkerError("INPUT_SHAPE_MISMATCH", "input row count differs from the request")
    return frame


def write_table(workdir: Path, request: dict, table) -> dict:
    """Write a result table (cuDF DataFrame) to the requested output path and describe it."""
    target = inside(workdir, request["output"]["path"], False)
    table.to_parquet(str(target), index=False)
    return {"path": request["output"]["path"], "sha256": sha256_file(target), "rows": int(len(table))}


def write_mask(workdir: Path, request: dict, mask) -> dict:
    """Write a boolean keep-mask (one column, same order as the input) and describe it."""
    import cudf

    target = inside(workdir, request["output"]["path"], False)
    cudf.DataFrame({"keep": mask.fillna(False).astype("bool")}).to_parquet(str(target), index=False)
    return {"path": request["output"]["path"], "sha256": sha256_file(target), "rows": int(len(mask))}


# --- exact dedupe with CuPy only (array-module generic: the CPU tests run the same code with NumPy) -------------
M64 = (1 << 64) - 1


def mix64(xp, values):
    """splitmix64 finalizer on a uint64 array (a bijection, so equal inputs stay equal and distinct inputs stay distinct)."""
    u = xp.uint64
    x = values + u(0x9E3779B97F4A7C15)
    x = (x ^ (x >> u(30))) * u(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> u(27))) * u(0x94D049BB133111EB)
    return x ^ (x >> u(31))


def string_row_hash(xp, data, offsets, seed, base):
    """64-bit polynomial hash of every row of a UTF-8 column given as (bytes, offsets). Vectorized, no atomics:
    a prefix sum of (byte+1)*base**position over all bytes, differenced per row (uint64 arithmetic wraps)."""
    u = xp.uint64
    rows = int(offsets.shape[0]) - 1
    lengths = offsets[1:] - offsets[:-1]
    total = int(data.shape[0])
    if total == 0:
        return mix64(xp, lengths.astype("uint64") + u(seed))
    longest = int(lengths.max())
    powers = xp.concatenate([xp.ones(1, dtype="uint64"), xp.cumprod(xp.full(max(longest - 1, 1), base, dtype="uint64"))])
    position = xp.arange(total, dtype="int64") - xp.repeat(offsets[:-1], lengths)
    weights = (data.astype("uint64") + u(1)) * powers[position]
    prefix = xp.concatenate([xp.zeros(1, dtype="uint64"), xp.cumsum(weights, dtype="uint64")])
    return mix64(xp, (prefix[offsets[1:]] - prefix[offsets[:-1]]) + lengths.astype("uint64") * u(0xD6E8FEB86659FD93) + u(seed))


def column_hashes(xp, column, rows):
    """(h1, h2) for one key column; ``column`` is {"kind": "int", values, null} or {"kind": "string", data, offsets, null}."""
    u = xp.uint64
    if column["kind"] == "int":
        raw = column["values"].astype("int64").view("uint64")
        h1, h2 = mix64(xp, raw), mix64(xp, raw ^ u(0xA5A5A5A5A5A5A5A5))
    else:
        h1 = string_row_hash(xp, column["data"], column["offsets"], 0x1234567, 1099511628211)
        h2 = string_row_hash(xp, column["data"], column["offsets"], 0x7654321, 6364136223846793005)
    null = column["null"]
    return xp.where(null, u(0x5555555555555555), h1), xp.where(null, u(0xAAAAAAAAAAAAAAAA), h2)


def rows_equal_to_representative(xp, column, members, representative):
    """True per member row when its key equals its group representative's key, compared on the real values/bytes."""
    null = column["null"]
    same_null = null[members] == null[representative]
    if column["kind"] == "int":
        return same_null & (null[members] | (column["values"][members] == column["values"][representative]))
    data, offsets = column["data"], column["offsets"]
    lengths = offsets[1:] - offsets[:-1]
    same_length = lengths[members] == lengths[representative]
    equal = same_null & (null[members] | same_length)
    candidates = xp.nonzero(equal & (lengths[members] > 0) & ~null[members])[0]
    if int(candidates.shape[0]):
        span = lengths[members][candidates]
        owner = xp.repeat(xp.arange(int(candidates.shape[0]), dtype="int64"), span)
        offset = xp.arange(int(owner.shape[0]), dtype="int64") - xp.repeat(xp.cumsum(span) - span, span)
        left = data[offsets[members][candidates][owner] + offset]
        right = data[offsets[representative][candidates][owner] + offset]
        wrong = xp.bincount(owner[left != right], minlength=int(candidates.shape[0]))
        equal[candidates] = equal[candidates] & (wrong == 0)
    return equal


def dedupe_first_mask(xp, columns, rows):
    """Keep-mask of the FIRST row of every distinct key (null equals null), exact: hash groups are verified byte for byte
    and a collision raises instead of returning a wrong answer."""
    if rows == 0:
        return xp.zeros(0, dtype="bool")
    h1 = xp.zeros(rows, dtype="uint64")
    h2 = xp.zeros(rows, dtype="uint64")
    u = xp.uint64
    for column in columns:
        a, b = column_hashes(xp, column, rows)
        h1 = mix64(xp, h1 * u(0x100000001B3) + a)
        h2 = mix64(xp, h2 * u(0xC2B2AE3D27D4EB4F) + b)
    index = xp.arange(rows, dtype="int64")
    order = xp.lexsort(xp.stack([index, h2, h1]))  # primary h1, then h2, then row position
    sorted1, sorted2 = h1[order], h2[order]
    starts = xp.ones(rows, dtype="bool")
    starts[1:] = (sorted1[1:] != sorted1[:-1]) | (sorted2[1:] != sorted2[:-1])
    group = xp.cumsum(starts) - 1
    firsts = order[xp.nonzero(starts)[0]]  # smallest row position of every hash group
    representative = firsts[group]
    for column in columns:
        if not bool(rows_equal_to_representative(xp, column, order, representative).all()):
            raise WorkerError("HASH_COLLISION", "two different keys shared a 128-bit hash; no result was produced")
    keep = xp.zeros(rows, dtype="bool")
    keep[firsts] = True
    return keep


def arrow_key_columns(table, names):
    """PyArrow columns -> the {"kind", ...} host arrays above. Floats and nested types are refused (not validated)."""
    import numpy as np
    import pyarrow as pa

    columns, total_bytes = [], 0
    for name in names:
        array = table[name].combine_chunks()
        kind = array.type
        null = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        if pa.types.is_null(kind):  # a column that is entirely null: every row equals every other row
            columns.append({"kind": "int", "values": np.zeros(len(array), dtype="int64"), "null": np.ones(len(array), dtype=bool)})
        elif pa.types.is_boolean(kind):
            values = np.asarray(array.fill_null(False).cast(pa.int64()).to_numpy(zero_copy_only=False), dtype="int64")
            columns.append({"kind": "int", "values": values, "null": null})
        elif pa.types.is_date32(kind):
            values = np.asarray(array.cast(pa.int32()).fill_null(0).cast(pa.int64()).to_numpy(zero_copy_only=False), dtype="int64")
            columns.append({"kind": "int", "values": values, "null": null})
        elif pa.types.is_integer(kind):
            filled = np.asarray(array.fill_null(0).to_numpy(zero_copy_only=False))
            columns.append({"kind": "int", "values": filled.astype("uint64").view("int64") if filled.dtype == np.uint64 else filled.astype("int64"),
                            "null": null})
        elif pa.types.is_string(kind) or pa.types.is_large_string(kind):
            large = array.cast(pa.large_string())
            buffers = large.buffers()
            offsets = np.frombuffer(buffers[1], dtype="int64")[large.offset: large.offset + len(large) + 1].copy()
            data = np.frombuffer(buffers[2], dtype="uint8")[int(offsets[0]): int(offsets[-1])] if buffers[2] is not None else np.zeros(0, "uint8")
            offsets = offsets - offsets[0]
            total_bytes += int(data.shape[0])
            if total_bytes > MAX_DEDUPE_BYTES:
                raise WorkerError("UNSUPPORTED_OPERATION", f"key text is larger than {MAX_DEDUPE_BYTES} bytes")
            columns.append({"kind": "string", "data": np.asarray(data, dtype="uint8"), "offsets": offsets, "null": null})
        else:
            raise WorkerError("UNSUPPORTED_OPERATION", f"dedupe_exact_cupy does not support the dtype of {name!r} ({kind})")
    return columns


def op_dedupe_exact_cupy(workdir, request, cupy, cudf):
    params = request["params"]
    names = params["columns"]
    if not names:
        raise WorkerError("UNSUPPORTED_OPERATION", "dedupe_exact_cupy needs explicit columns")
    table = load_arrow(workdir, request)
    if not 0 < table.num_rows <= MAX_DEDUPE_ROWS:
        raise WorkerError("UNSUPPORTED_OPERATION", f"rows must be 1..{MAX_DEDUPE_ROWS}")
    host = arrow_key_columns(table, names)
    device_columns = []
    for item in host:
        device_columns.append({key: (cupy.asarray(value) if key != "kind" else value) for key, value in item.items()})
    keep = dedupe_first_mask(cupy, device_columns, table.num_rows)
    cupy.cuda.runtime.deviceSynchronize()
    mask = cupy.asnumpy(keep)
    return {"output": write_arrow(workdir, request, {"keep": mask}), "result": {"kept": int(mask.sum())}}


# (wheel names to try, library file prefixes) in dependency order: NVRTC and nvJitLink before cuSPARSE/cuSOLVER, cuBLASLt before cuBLAS.
NVIDIA_PRELOAD = (
    (("nvidia-cuda-nvrtc", "nvidia-cuda-nvrtc-cu13"), ("libnvrtc-builtins.so.", "libnvrtc.so.")),
    (("nvidia-nvjitlink", "nvidia-nvjitlink-cu13"), ("libnvJitLink.so.",)),
    (("nvidia-cublas", "nvidia-cublas-cu13"), ("libcublasLt.so.", "libcublas.so.")),
    (("nvidia-cusparse", "nvidia-cusparse-cu13"), ("libcusparse.so.",)),
    (("nvidia-cusolver", "nvidia-cusolver-cu13"), ("libcusolver.so.",)),
    (("nvidia-curand", "nvidia-curand-cu13"), ("libcurand.so.",)),
    (("nvidia-nccl-cu13",), ("libnccl.so.",)),
)


def preload_nvidia_libs():
    """Open the NVIDIA wheel libraries cuVS, cuML and cuGraph need by absolute path (ctypes) before they are imported.

    The cuVS wheels find cuBLAS/cuSOLVER/NCCL through an RPATH beside themselves (``$ORIGIN/../../nvidia/...``) or through ``LD_LIBRARY_PATH``.
    On molab the base environment's site-packages (where those wheels already are) differs from the notebook environment's (where the cuVS wheels
    are installed) and this worker deliberately does not inherit ``LD_LIBRARY_PATH``, so the lookup fails (``libnccl.so.2``/``libcublas.so.13``
    not found). No environment variable and no search path is set; each library of an already installed wheel is opened with ctypes, the way PyTorch
    preloads its NVIDIA libraries. Never fatal: the result is diagnostic."""
    import ctypes
    import importlib.metadata as metadata

    result = {"loaded": [], "missing": [], "errors": []}
    for names, prefixes in NVIDIA_PRELOAD:
        files = None
        for name in names:
            try:
                files = metadata.files(name)
            except metadata.PackageNotFoundError:
                files = None
            if files:
                break
        if not files:
            result["missing"].append(names[0])
            continue
        for prefix in prefixes:
            match = next((Path(str(f.locate())) for f in files if f.name.startswith(prefix) and Path(str(f.locate())).is_file()), None)
            if match is None:
                result["missing"].append(prefix)
                continue
            try:
                ctypes.CDLL(str(match), ctypes.RTLD_GLOBAL)
                result["loaded"].append(match.name)
            except OSError as error:
                result["errors"].append(f"{match.name}: {error}"[:200])
    return result


def smoke(component, cupy, cudf):
    """One tiny synchronized operation per component; returns the description or raises."""
    if component == "cupy":
        if int(cupy.arange(10).sum()) != 45:
            raise WorkerError("OPERATION_ERROR", "CuPy smoke sum was wrong")
        return "cupy.arange(10).sum() == 45"
    if component == "cudf":
        if int(cudf.Series([1, 2, 3]).sum()) != 6:
            raise WorkerError("OPERATION_ERROR", "cuDF smoke sum was wrong")
        return "cudf.Series.sum == 6"
    if component == "cuvs":
        preload_nvidia_libs()
        try:
            from cuvs.neighbors import brute_force
        except ImportError as error:
            raise WorkerError("CUVS_NOT_INSTALLED", f"{type(error).__name__}: {error}") from None
        base = cupy.asarray([[0.0, 0.0], [0.0, 1.0], [9.0, 9.0], [9.0, 8.0]], dtype="float32")
        index = brute_force.build(base, metric="sqeuclidean")
        _, neighbors = brute_force.search(index, base, 1)
        cupy.cuda.runtime.deviceSynchronize()
        if cupy.asarray(neighbors).ravel().tolist() != [0, 1, 2, 3]:
            raise WorkerError("OPERATION_ERROR", "cuVS smoke search returned the wrong neighbors")
        return "brute_force.search self-neighbors == [0,1,2,3]"
    raise WorkerError("UNSUPPORTED_OPERATION", f"unknown component {component!r}")


def op_probe(workdir, request, cupy, cudf):
    """``components`` must all pass (default: cupy). ``detect`` components are tried and reported, never fatal."""
    params = request.get("params") or {}
    required = list(params.get("components") or ["cupy"])
    outcome = {"operations": list(OPERATIONS), "components": required, "smoke": {}}
    for component in required:
        outcome["smoke"][component] = smoke(component, cupy, cudf)
    available = {c: True for c in required}
    for component in params.get("detect") or []:
        if component in available:
            continue
        try:
            if component == "cudf" and cudf is None:
                import cudf as loaded  # noqa: F401
                cudf = loaded
            outcome["smoke"][component] = smoke(component, cupy, cudf)
            available[component] = True
        except Exception as error:  # absence is information, not an error
            available[component] = False
            outcome.setdefault("unavailable", {})[component] = f"{type(error).__name__}"[:60]
    outcome["available"] = available
    cupy.cuda.runtime.deviceSynchronize()
    return {"result": outcome}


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


def free_name(frame, name: str) -> str:
    """A helper column name no user column already has (a user column must never be overwritten)."""
    while name in frame.columns:
        name += "_"
    return name


def op_dedupe_exact(workdir, request, cupy, cudf):
    params = request["params"]
    columns = params["columns"]
    if not columns:
        raise WorkerError("UNSUPPORTED_OPERATION", "dedupe_exact needs explicit columns")
    frame = load(workdir, request, cudf)
    pos = free_name(frame, "__atalla_pos")
    frame[pos] = cupy.arange(len(frame), dtype="int64")
    first = frame.drop_duplicates(subset=columns, keep="first")[pos]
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


def op_aggregate(workdir, request, cupy, cudf):
    """Group-by with count/min/max/n_unique/sum. Result keeps first-appearance order (via min row position)."""
    params = request["params"]
    keys, items = params["group_by"], params["aggregations"]
    for item in items:
        if item["function"] not in AGG_FUNCTIONS:
            raise WorkerError("UNSUPPORTED_OPERATION", f"aggregation {item['function']!r} is not supported")
    frame = load(workdir, request, cudf)
    pos, size = free_name(frame, "__atalla_pos"), free_name(frame, "__atalla_size")
    frame[pos] = cupy.arange(len(frame), dtype="int64")
    spec, has_null = {pos: ["min"]}, {}
    for item in items:
        if item["function"] == "count":
            continue
        column, function = item["column"], "nunique" if item["function"] == "n_unique" else item["function"]
        if function not in spec.setdefault(column, []):
            spec[column].append(function)
        if function == "nunique" and column not in has_null:   # cuDF's nunique skips nulls; the CPU engine counts null as a value
            flag = has_null[column] = free_name(frame, f"__atalla_null{len(has_null)}")
            frame[flag] = frame[column].isna().astype("int8")
            spec[flag] = ["max"]
    grouped = frame.groupby(keys, sort=False, dropna=False)
    sizes = grouped.size().reset_index(name=size)
    out = grouped.agg(spec)
    out.columns = ["__".join(c) if isinstance(c, tuple) else c for c in out.columns]
    out = out.reset_index().merge(sizes, on=keys, how="left")
    out = out.sort_values(f"{pos}__min").reset_index(drop=True)
    result = cudf.DataFrame({k: out[k] for k in keys})
    for item in items:
        function = item["function"]
        source = size if function == "count" else f"{item['column']}__" + ("nunique" if function == "n_unique" else function)
        values = out[source]
        if function == "sum":   # an all-null group sums to 0 on the CPU engine, to null in cuDF
            values = values.fillna(0)
        if function == "n_unique":
            values = values.fillna(0) + out[f"{has_null[item['column']]}__max"]
        result[item["alias"]] = values
    cupy.cuda.runtime.deviceSynchronize()
    return {"output": write_table(workdir, request, result), "result": {"groups": int(len(result))}}


def op_jaccard_pairs(workdir, request, cupy, cudf):
    """Exact Jaccard over precomputed shingle-hash sets via a sparse product. Bounded rows and pairs."""
    import cupyx.scipy.sparse as sparse

    params = request["params"]
    rows, numerator, denominator = int(params["rows"]), int(params["threshold_num"]), int(params["threshold_den"])
    if not 0 < rows <= MAX_JACCARD_ROWS or not 0 < numerator <= denominator:
        raise WorkerError("UNSUPPORTED_OPERATION", f"rows must be 1..{MAX_JACCARD_ROWS} and 0 < threshold <= 1")
    frame = load_arrow(workdir, request)
    row = cupy.asarray(frame["row"].to_numpy().astype("int32"))
    codes = cupy.unique(cupy.asarray(frame["h"].to_numpy()), return_inverse=True)[1].astype("int32")
    # cupyx sparse supports only bool/float/complex data; float64 holds these small integer counts exactly (< 2**53).
    matrix = sparse.csr_matrix((cupy.ones(len(row), dtype="float64"), (row, codes)), shape=(rows, int(codes.max()) + 1))
    matrix.sum_duplicates()
    matrix.data[:] = 1  # sets, not bags
    inter = sparse.triu((matrix @ matrix.T).tocsr(), k=1).tocoo()
    sizes = cupy.rint(cupy.asarray(matrix.sum(axis=1)).ravel()).astype("int64")
    i, j, shared = inter.row.astype("int64"), inter.col.astype("int64"), cupy.rint(inter.data).astype("int64")
    union = sizes[i] + sizes[j] - shared
    keep = shared * denominator >= numerator * union  # exact integer comparison, no float division
    i, j, shared, union = i[keep], j[keep], shared[keep], union[keep]
    order = cupy.lexsort(cupy.stack([j, i]))
    if int(len(i)) > MAX_PAIRS:
        raise WorkerError("TOO_MANY_PAIRS", f"more than {MAX_PAIRS} pairs; raise the threshold")
    cupy.cuda.runtime.deviceSynchronize()
    columns = {"i": cupy.asnumpy(i[order]), "j": cupy.asnumpy(j[order]), "shared": cupy.asnumpy(shared[order]), "union": cupy.asnumpy(union[order])}
    return {"output": write_arrow(workdir, request, columns), "result": {"pairs": int(len(columns["i"]))}}


def op_cuvs_search(workdir, request, cupy, cudf):
    preload = preload_nvidia_libs()
    try:
        from cuvs.neighbors import brute_force
    except ImportError as error:
        raise WorkerError("CUVS_NOT_INSTALLED", f"{type(error).__name__}: {error} (NVIDIA library preload: {preload})") from None
    params = request["params"]
    k, metric, dimensions = int(params["k"]), params["metric"], int(params["dimensions"])
    if metric not in ("sqeuclidean", "inner_product") or not 0 < k <= MAX_K or not 0 < dimensions <= MAX_DIMENSIONS:
        raise WorkerError("UNSUPPORTED_OPERATION", "metric, k or dimensions outside the allowlist")
    import numpy as np

    base_frame, query_frame = load_arrow(workdir, request), load_arrow(workdir, request, "input2")
    if base_frame.num_rows > MAX_VECTORS or k > base_frame.num_rows:
        raise WorkerError("UNSUPPORTED_OPERATION", "too many vectors or k larger than the base set")
    columns = [f"v{n}" for n in range(dimensions)]
    base = cupy.asarray(np.stack([base_frame[c].to_numpy() for c in columns], axis=1).astype("float32"))
    queries = cupy.asarray(np.stack([query_frame[c].to_numpy() for c in columns], axis=1).astype("float32"))
    index = brute_force.build(base, metric=metric)
    distances, neighbors = brute_force.search(index, queries, k)
    distances, neighbors = cupy.asarray(distances), cupy.asarray(neighbors)
    cupy.cuda.runtime.deviceSynchronize()
    count = int(queries.shape[0])
    result = {"q": cupy.asnumpy(cupy.repeat(cupy.arange(count, dtype="int64"), k)),
              "rank": cupy.asnumpy(cupy.tile(cupy.arange(k, dtype="int64"), count)),
              "neighbor": cupy.asnumpy(neighbors.astype("int64").ravel()), "distance": cupy.asnumpy(distances.astype("float64").ravel())}
    return {"output": write_arrow(workdir, request, result), "result": {"queries": count, "k": k}}


def op_diag_cudf_polars(workdir, request, cupy, cudf):
    import polars as pl

    column = request["params"]["column"]
    path = inside(workdir, request["input"]["path"], True)
    if sha256_file(path) != request["input"]["sha256"]:
        raise WorkerError("INPUT_HASH_MISMATCH", "input file does not match the requested SHA-256")
    counts = (pl.scan_parquet(str(path)).group_by(column).len().collect(engine=pl.GPUEngine(raise_on_fail=True)))
    return {"result": {"counts": {str(k): int(v) for k, v in counts.rows()}, "engine": "polars.GPUEngine(raise_on_fail=True)"}}


def op_diag_dask_cudf(workdir, request, cupy, cudf):
    import dask_cudf

    params = request["params"]
    frame = load(workdir, request, cudf)
    partitions = max(1, min(int(params.get("partitions", 4)), 64))
    counts = dask_cudf.from_cudf(frame, npartitions=partitions).groupby(params["column"]).size().compute()
    return {"result": {"counts": {str(k): int(v) for k, v in counts.to_pandas().items()}, "partitions": partitions,
                       "note": "single GPU; partitions are not multi-GPU"}}


def op_diag_rmm(workdir, request, cupy, cudf):
    import rmm

    size = int(request["params"]["bytes"])
    if not 0 < size <= MAX_RMM_BYTES:
        raise WorkerError("UNSUPPORTED_OPERATION", f"bytes must be 1..{MAX_RMM_BYTES}")
    buffer = rmm.DeviceBuffer(size=size)
    cupy.cuda.runtime.deviceSynchronize()
    return {"result": {"allocated_bytes": int(buffer.size)}}


def op_diag_cuml_kmeans(workdir, request, cupy, cudf):
    from cuml.cluster import KMeans

    params = request["params"]
    clusters = int(params["clusters"])
    frame = load(workdir, request, cudf)
    values = frame[params["column"]].astype("float32").to_cupy().reshape(-1, 1)
    if not 1 < clusters <= 64 or len(values) < clusters:
        raise WorkerError("UNSUPPORTED_OPERATION", "clusters must be 2..64 and no more than the rows")
    model = KMeans(n_clusters=clusters, random_state=0).fit(values)
    labels = cupy.asarray(model.labels_)
    cupy.cuda.runtime.deviceSynchronize()
    sizes = [int((labels == c).sum()) for c in range(clusters)]
    centers = sorted(float(c) for c in cupy.asarray(model.cluster_centers_).ravel())
    return {"result": {"labels": int(len(labels)), "cluster_sizes": sizes, "centers": centers,
                       "note": "diagnostic clustering, not a classifier"}}


def op_diag_cugraph_pagerank(workdir, request, cupy, cudf):
    import cugraph

    edges = load(workdir, request, cudf)
    graph = cugraph.Graph()
    graph.from_cudf_edgelist(edges, source="src", destination="dst")
    ranks = cugraph.pagerank(graph)
    cupy.cuda.runtime.deviceSynchronize()
    scores = ranks["pagerank"]
    return {"result": {"vertices": int(len(ranks)), "mass": float(scores.sum()), "min": float(scores.min()),
                       "semantics": "directed, unweighted, explicit edge list (src,dst)"}}


# --- generated, deterministic workloads (nothing is read from the caller: no paths, no rows) ---------------------------------
MAX_SYNTHETIC_ROWS = 200_000
REGIONS = ("North", "South", "East", "West")


def synthetic_transactions(rows: int, seed: int):
    """Deterministic synthetic transactions in exact integer cents: region (4), day (1..30) and amount 1.00-999.99."""
    import numpy as np

    if not 1_000 <= rows <= MAX_SYNTHETIC_ROWS:
        raise WorkerError("UNSUPPORTED_OPERATION", f"rows must be 1000..{MAX_SYNTHETIC_ROWS}")
    if not 0 <= seed < 2**31:
        raise WorkerError("UNSUPPORTED_OPERATION", "seed must be 0..2^31-1")
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 4, rows, dtype=np.int32), rng.integers(1, 31, rows, dtype=np.int32), rng.integers(100, 100_000, rows, dtype=np.int64))


def op_analytics_synthetic(workdir, request, cupy, cudf):
    """Group-by sums, de-duplication and a Parquet round trip on synthetic transactions, each compared with a NumPy reference."""
    import hashlib

    import numpy as np

    params = request["params"]
    rows, seed = int(params["rows"]), int(params.get("seed", 42))
    region, day, amount = synthetic_transactions(rows, seed)
    digest = hashlib.sha256(region.tobytes() + day.tobytes() + amount.tobytes()).hexdigest()
    started = time.perf_counter()
    expected_region = np.zeros(4, dtype=np.int64)
    expected_day = np.zeros(31, dtype=np.int64)
    np.add.at(expected_region, region, amount)
    np.add.at(expected_day, day, amount)
    reference_unique = len(np.unique(np.column_stack((region, day, amount)), axis=0))
    cpu_seconds = time.perf_counter() - started

    def gpu_pass():
        begin = time.perf_counter()
        frame = cudf.DataFrame({"region": region, "day": day, "amount": amount})
        by_region = frame.groupby("region")["amount"].sum().sort_index().to_numpy()
        by_day = frame.groupby("day")["amount"].sum().sort_index().to_numpy()
        unique = len(frame.drop_duplicates())
        cupy.cuda.runtime.deviceSynchronize()
        return frame, by_region, by_day, unique, time.perf_counter() - begin

    _, _, _, _, first = gpu_pass()          # first pass includes kernel compilation and allocator warm-up
    frame, by_region, by_day, unique, warm = gpu_pass()
    if not np.array_equal(by_region, expected_region) or not np.array_equal(by_day, expected_day[1:]) or unique != reference_unique:
        raise WorkerError("CPU_REFERENCE_MISMATCH", "the GPU result differs from the NumPy reference")
    path = workdir / "synthetic.parquet"
    frame.to_parquet(path)
    again = cudf.read_parquet(path)
    if not frame.equals(again):
        raise WorkerError("PARQUET_ROUNDTRIP_MISMATCH", "cuDF Parquet round trip changed the data")
    return {"result": {"synthetic": True, "rows": rows, "seed": seed, "input_sha256": digest, "unique_rows": unique,
                       "duplicates": rows - unique, "total_cents": int(by_region.sum()),
                       "by_region": [{"region": r, "cents": int(v)} for r, v in zip(REGIONS, by_region)],
                       "by_day": [{"day": i + 1, "cents": int(v)} for i, v in enumerate(by_day)],
                       "parquet_roundtrip_equal": True, "parquet_bytes": path.stat().st_size,
                       "gpu_seconds_first": round(first, 4), "gpu_seconds_warm": round(warm, 4), "cpu_reference_seconds": round(cpu_seconds, 4),
                       "reference_match": True,
                       "note": "timings are measured on this run only; the CPU figure is the NumPy reference and not a tuned CPU baseline"}}


def op_diag_cupy_reduce(workdir, request, cupy, cudf):
    import numpy as np

    rows = int(request["params"].get("rows", 1_000_000))
    if not 1_000 <= rows <= 4_000_000:
        raise WorkerError("UNSUPPORTED_OPERATION", "rows must be 1000..4000000")
    values = np.random.default_rng(int(request["params"].get("seed", 1))).integers(-1000, 1000, rows, dtype=np.int64)
    total = int(cupy.asarray(values).sum().item())
    cupy.cuda.runtime.deviceSynchronize()
    if total != int(values.sum()):
        raise WorkerError("CPU_REFERENCE_MISMATCH", "CuPy sum differs from NumPy")
    return {"result": {"rows": rows, "sum": total, "reference_match": True}}


def op_diag_pylibraft(workdir, request, cupy, cudf):
    import numpy as np
    from pylibraft.common import Handle, device_ndarray
    from pylibraft.random import rmat

    handle = Handle()
    host = np.arange(1000, dtype=np.float32).reshape(100, 10)
    device_array = device_ndarray(host)
    handle.sync()
    if not np.array_equal(device_array.copy_to_host(), host):
        raise WorkerError("CPU_REFERENCE_MISMATCH", "pylibraft device array round trip changed the data")
    edges = device_ndarray.empty((256, 2), dtype=np.int32)
    rmat(edges, device_ndarray(np.full(16, 0.25, dtype=np.float32)), 4, 4, seed=1, handle=handle)
    handle.sync()
    found = edges.copy_to_host()
    if found.shape != (256, 2) or found.min() < 0 or found.max() >= 16:
        raise WorkerError("CPU_REFERENCE_MISMATCH", "RMAT edges outside the 16-vertex graph")
    return {"result": {"roundtrip_equal": True, "rmat_edges": int(found.shape[0]), "vertices": 16, "handle_synchronized": True}}


def op_diag_cuvs_distance(workdir, request, cupy, cudf):
    """Pairwise distances. In RAPIDS 26.12 this lives in cuVS (``pylibraft.distance`` no longer exists)."""
    import numpy as np
    from cuvs.distance import pairwise_distance

    rng = np.random.default_rng(3)
    left, right = rng.standard_normal((50, 8)).astype(np.float32), rng.standard_normal((40, 8)).astype(np.float32)
    got = cupy.asnumpy(cupy.asarray(pairwise_distance(cupy.asarray(left), cupy.asarray(right), metric="euclidean")))
    expected = np.sqrt(((left[:, None, :] - right[None, :, :]) ** 2).sum(-1))
    error = float(np.abs(got - expected).max())
    if error > 1e-4:
        raise WorkerError("CPU_REFERENCE_MISMATCH", f"distance error {error}")
    return {"result": {"shape": list(got.shape), "max_abs_error": error, "metric": "euclidean"}}


def op_diag_nvforest(workdir, request, cupy, cudf):
    """GPU forest inference of a small scikit-learn forest, compared with scikit-learn's own predictions."""
    import numpy as np
    import nvforest
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 6)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(np.int32)
    model = RandomForestClassifier(n_estimators=8, max_depth=5, random_state=0).fit(x, y)
    forest = nvforest.load_from_sklearn(model, device="gpu")
    predicted = forest.predict(x)
    predicted = cupy.asnumpy(predicted) if hasattr(predicted, "__cuda_array_interface__") else np.asarray(predicted)
    agreement = float((predicted.astype(int).ravel() == model.predict(x)).mean())
    if agreement != 1.0:
        raise WorkerError("CPU_REFERENCE_MISMATCH", f"forest agreement {agreement}")
    return {"result": {"forest": type(forest).__name__, "trees": 8, "rows": 500, "agreement_with_sklearn": agreement}}


RAFT_DASK_CHILD = """
import json, sys
sys.path[:0] = json.loads(sys.argv[1])
print("STAGE import", flush=True)
from dask.distributed import Client, get_worker
from dask_cuda import LocalCUDACluster
from raft_dask.common import Comms, local_handle, perform_test_comms_allreduce
def allreduce(session):
    return bool(perform_test_comms_allreduce(local_handle(session, dask_worker=get_worker()), 0))
print("STAGE cluster", flush=True)
with LocalCUDACluster(CUDA_VISIBLE_DEVICES="0", n_workers=1, processes=True, silence_logs=40) as cluster, Client(cluster) as client:
    # The NCCL root must live in the worker: with the default (scheduler, in this process) or "client", Comms.init() hangs or segfaults on molab
    # (Atalla-AI/atalla#90, isolated 2027-01-02). "worker" is a documented placement of raft_dask.common.Comms.
    comms = Comms(client=client, nccl_root_location="worker")
    print("STAGE comms_init", flush=True)
    comms.init()
    try:
        print("STAGE comms_operation", flush=True)
        reduced = [client.submit(allreduce, comms.sessionId, pure=False, workers=[w]).result(timeout=30) for w in comms.worker_addresses]
        print(json.dumps({"workers": len(client.scheduler_info()["workers"]), "comms_initialized": bool(comms.sessionId), "allreduce_ok": all(reduced)}))
    finally:
        print("STAGE destroy", flush=True)
        comms.destroy()
"""
RAFT_DASK_TIMEOUT_S = 90   # a cold first import of the RAPIDS libraries is slow; measured warm: about 8 s


def last_stage(output: str) -> str:
    """The last `STAGE <name>` marker the child printed: where it was when it hung or died."""
    stages = [line.split(" ", 1)[1].strip() for line in (output or "").splitlines() if line.startswith("STAGE ")]
    return stages[-1] if stages else "before import"


def scrub_tail(text: str, limit: int = 600) -> str:
    """A short, single-line stderr tail that carries no home path, token-like value or control characters."""
    import re

    text = re.sub(r"(?i)(token|key|secret|password)=\S+", r"\1=<redacted>", text or "")
    text = re.sub(r"/home/[^/\s]+", "/home/<user>", text)
    text = re.sub(r"[^\x20-\x7e\n]", "?", text)
    return " | ".join(line.strip() for line in text.strip().splitlines()[-6:])[-limit:]


def op_diag_raft_dask(workdir, request, cupy, cudf):
    """Initialise RAFT communicators on a one-worker local CUDA cluster and run one all-reduce over it. This proves the init path and a minimal
    communicator operation on ONE GPU, not multi-GPU scaling. It runs in a child process with a hard limit, and a hang or a crash becomes a reported
    failure that says which stage it reached and what the child wrote to stderr (bounded and scrubbed), not a stuck worker or a bare BLOCKED.
    History: on the molab sandbox of 2026-12-17 `Comms.init()` hung once and segfaulted on the next attempt; on 2026-12-23 one 60 s timeout was
    recorded in a notebook run and not reproduced in three later runs (about 8 s each), so the cause of that timeout is unestablished."""
    import os
    import signal
    import subprocess
    import tempfile

    with tempfile.TemporaryFile("w+") as errors:
        child = subprocess.Popen([sys.executable, "-I", "-u", "-c", RAFT_DASK_CHILD, json.dumps(sys.path[:8])], stdout=subprocess.PIPE,
                                 stderr=errors, text=True, start_new_session=True)
        try:
            try:
                out, _ = child.communicate(timeout=RAFT_DASK_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)   # the cluster's worker processes are in the same group; nothing else is signalled
                out, _ = child.communicate()
                errors.seek(0)
                raise WorkerError("RAFT_DASK_COMMS_TIMEOUT", f"RAFT communicator did not finish in {RAFT_DASK_TIMEOUT_S} s; last stage: {last_stage(out)}; "
                                                             f"stderr: {scrub_tail(errors.read())}") from None
        finally:
            # The Dask worker processes live in the child's group. When the child itself dies (a segmentation fault in communicator
            # initialisation was seen on molab) they used to be left running and orphaned, holding GPU memory and ports for the next attempt.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass   # the whole group already exited
        errors.seek(0)
        tail = scrub_tail(errors.read())
    if child.returncode != 0:
        raise WorkerError("RAFT_DASK_COMMS_FAILED", f"the child exited with status {child.returncode} (negative = killed by that signal; -11 is a segmentation fault); "
                                                    f"last stage: {last_stage(out)}; stderr: {tail}")
    result_lines = [line for line in out.splitlines() if line.startswith("{")]   # STAGE markers share stdout; the result is the JSON line
    if not result_lines:
        raise WorkerError("RAFT_DASK_COMMS_FAILED", f"the child finished without a result; last stage: {last_stage(out)}; stderr: {tail}")
    found = json.loads(result_lines[-1])
    if not found.get("allreduce_ok"):
        raise WorkerError("RAFT_DASK_COMMS_FAILED", f"communicator initialised but the all-reduce check returned {found.get('allreduce_ok')}")
    return {"result": {**found, "gpus": 1, "note": "single GPU: communicator setup and a one-rank all-reduce; multi-GPU scaling is not tested"}}


def op_diag_cucim(workdir, request, cupy, cudf):
    """cuCIM Gaussian filter against scikit-image. `import cucim` is probed in a child process first. Measured on molab (2026-12-17): it imports
    in this worker's clean environment but HANGS when the notebook's LD_LIBRARY_PATH (the baseline's nvidia/cu13/lib) is inherited, so the worker
    never inherits it; a hang must still become a reported failure, not a stuck worker."""
    import subprocess

    probe = [sys.executable, "-I", "-c", "import sys; sys.path[:0]=%r; import cucim" % (sys.path[:6],)]
    try:
        done = subprocess.run(probe, capture_output=True, timeout=25)
    except subprocess.TimeoutExpired:
        raise WorkerError("CUCIM_IMPORT_TIMEOUT", "importing cuCIM did not finish in 25 s (libcucim initializer hangs on this host)") from None
    if done.returncode != 0:
        raise WorkerError("CUCIM_NOT_INSTALLED", "cuCIM could not be imported")
    import numpy as np
    from cucim.skimage.filters import gaussian
    from skimage.filters import gaussian as cpu_gaussian

    image = np.random.default_rng(5).random((64, 64)).astype(np.float32)
    got = cupy.asnumpy(gaussian(cupy.asarray(image), sigma=1.5, mode="nearest"))
    error = float(np.abs(got - cpu_gaussian(image, sigma=1.5, mode="nearest")).max())
    if error > 1e-4:
        raise WorkerError("CPU_REFERENCE_MISMATCH", f"filter error {error}")
    return {"result": {"shape": [64, 64], "max_abs_error": error}}


HANDLERS = {"probe": op_probe, "filter": op_filter, "dedupe_exact": op_dedupe_exact, "dedupe_exact_cupy": op_dedupe_exact_cupy, "profile": op_profile,
            "aggregate": op_aggregate, "jaccard_pairs": op_jaccard_pairs, "cuvs_search": op_cuvs_search,
            "diag_cudf_polars": op_diag_cudf_polars, "diag_dask_cudf": op_diag_dask_cudf, "diag_rmm": op_diag_rmm,
            "diag_cuml_kmeans": op_diag_cuml_kmeans, "diag_cugraph_pagerank": op_diag_cugraph_pagerank,
            "diag_cupy_reduce": op_diag_cupy_reduce, "diag_pylibraft": op_diag_pylibraft, "diag_cuvs_distance": op_diag_cuvs_distance,
            "diag_nvforest": op_diag_nvforest, "diag_raft_dask": op_diag_raft_dask, "diag_cucim": op_diag_cucim,
            "analytics_synthetic": op_analytics_synthetic}


def handle(request: dict, workdir: Path) -> dict:
    if request.get("protocol") != PROTOCOL:
        raise WorkerError("PROTOCOL_MISMATCH", "unsupported protocol")
    operation = request.get("op")
    if operation not in OPERATIONS:
        raise WorkerError("UNSUPPORTED_OPERATION", f"operation {operation!r} is not allowlisted")
    started = time.perf_counter()
    components = (request.get("params") or {}).get("components") or []
    try:
        if operation in PRELOAD_FIRST:
            preload_nvidia_libs()  # before cuDF: importing cuDF first left cuML KMeans segfaulting in fit (molab, 2026-12-16)
        import cupy

        cudf = None
        if operation in CUDF_OPERATIONS or (operation == "probe" and "cudf" in components):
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
    return {"backend": backend_for(operation), "device": info, "versions": versions(), "synchronized": True,
            "seconds": round(time.perf_counter() - started, 4), **outcome}


def main(argv: list[str]) -> int:
    request_path, response_path, workdir = argv[1], argv[2], Path(argv[3]).resolve()
    response = {"protocol": PROTOCOL, "worker_version": WORKER_VERSION, "request_id": None, "status": "error"}
    try:
        request = json.loads(Path(request_path).read_text())
        response["request_id"] = request.get("request_id")
        response["op"] = request.get("op")
        for extra in request.get("extra_overlays") or []:   # added first, so the main overlay stays ahead of them
            sys.path.insert(0, extra)
        if request.get("overlay"):   # before any third-party import; the parent validated the folder
            sys.path.insert(0, request["overlay"])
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
