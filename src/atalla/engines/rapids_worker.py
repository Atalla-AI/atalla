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
WORKER_VERSION = "2"
OPERATIONS = ("probe", "filter", "dedupe_exact", "profile", "aggregate", "jaccard_pairs", "cuvs_search",
              "diag_cudf_polars", "diag_dask_cudf", "diag_rmm", "diag_cuml_kmeans", "diag_cugraph_pagerank")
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
    if operation == "jaccard_pairs":
        return "cupy-gpu"
    return "rapids-diagnostic-gpu" if operation.startswith("diag_") else "cudf-gpu"
PACKAGES = ("cudf-cu13", "rmm-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "cuml-cu13",
            "cugraph-cu13", "cupy-cuda13x", "cuvs-cu13", "polars", "pyarrow", "numpy")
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


def op_probe(workdir, request, cupy, cudf):
    result = cudf.Series([1, 2, 3]).sum()
    if int(result) != 6:
        raise WorkerError("OPERATION_ERROR", "cuDF smoke sum was wrong")
    outcome = {"smoke": "cudf.Series.sum == 6", "operations": list(OPERATIONS)}
    if "cuvs" in (request.get("params") or {}).get("components", []):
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
        outcome["cuvs_smoke"] = "brute_force.search self-neighbors == [0,1,2,3]"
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


def op_aggregate(workdir, request, cupy, cudf):
    """Group-by with count/min/max/n_unique/sum. Result keeps first-appearance order (via min row position)."""
    params = request["params"]
    keys, items = params["group_by"], params["aggregations"]
    for item in items:
        if item["function"] not in AGG_FUNCTIONS:
            raise WorkerError("UNSUPPORTED_OPERATION", f"aggregation {item['function']!r} is not supported")
    frame = load(workdir, request, cudf)
    frame["__pos"] = cupy.arange(len(frame), dtype="int64")
    spec = {"__pos": ["min"]}
    for item in items:
        if item["function"] == "count":
            continue
        spec.setdefault(item["column"], []).append("nunique" if item["function"] == "n_unique" else item["function"])
    grouped = frame.groupby(keys, sort=False, dropna=False)
    sizes = grouped.size().reset_index(name="__size")
    out = grouped.agg(spec)
    out.columns = ["__".join(c) if isinstance(c, tuple) else c for c in out.columns]
    out = out.reset_index().merge(sizes, on=keys, how="left")
    out = out.sort_values("__pos__min").reset_index(drop=True)
    result = cudf.DataFrame({k: out[k] for k in keys})
    for item in items:
        function = item["function"]
        source = "__size" if function == "count" else f"{item['column']}__" + ("nunique" if function == "n_unique" else function)
        result[item["alias"]] = out[source]
    cupy.cuda.runtime.deviceSynchronize()
    return {"output": write_table(workdir, request, result), "result": {"groups": int(len(result))}}


def op_jaccard_pairs(workdir, request, cupy, cudf):
    """Exact Jaccard over precomputed shingle-hash sets via a sparse product. Bounded rows and pairs."""
    import cupyx.scipy.sparse as sparse

    params = request["params"]
    rows, numerator, denominator = int(params["rows"]), int(params["threshold_num"]), int(params["threshold_den"])
    if not 0 < rows <= MAX_JACCARD_ROWS or not 0 < numerator <= denominator:
        raise WorkerError("UNSUPPORTED_OPERATION", f"rows must be 1..{MAX_JACCARD_ROWS} and 0 < threshold <= 1")
    frame = load(workdir, request, cudf)
    row = frame["row"].astype("int32").to_cupy()
    codes = cupy.unique(frame["h"].to_cupy(), return_inverse=True)[1].astype("int32")
    matrix = sparse.csr_matrix((cupy.ones(len(row), dtype="int32"), (row, codes)), shape=(rows, int(codes.max()) + 1))
    matrix.sum_duplicates()
    matrix.data[:] = 1  # sets, not bags
    inter = sparse.triu((matrix @ matrix.T).tocsr(), k=1).tocoo()
    sizes = cupy.asarray(matrix.sum(axis=1)).ravel().astype("int64")
    i, j, shared = inter.row.astype("int64"), inter.col.astype("int64"), inter.data.astype("int64")
    union = sizes[i] + sizes[j] - shared
    keep = shared * denominator >= numerator * union  # exact integer comparison, no float division
    i, j, shared, union = i[keep], j[keep], shared[keep], union[keep]
    order = cupy.lexsort(cupy.stack([j, i]))
    if int(len(i)) > MAX_PAIRS:
        raise WorkerError("TOO_MANY_PAIRS", f"more than {MAX_PAIRS} pairs; raise the threshold")
    result = cudf.DataFrame({"i": i[order], "j": j[order], "shared": shared[order], "union": union[order]})
    cupy.cuda.runtime.deviceSynchronize()
    return {"output": write_table(workdir, request, result), "result": {"pairs": int(len(result))}}


def op_cuvs_search(workdir, request, cupy, cudf):
    try:
        from cuvs.neighbors import brute_force
    except ImportError as error:
        raise WorkerError("CUVS_NOT_INSTALLED", f"{type(error).__name__}: {error}") from None
    params = request["params"]
    k, metric, dimensions = int(params["k"]), params["metric"], int(params["dimensions"])
    if metric not in ("sqeuclidean", "inner_product") or not 0 < k <= MAX_K or not 0 < dimensions <= MAX_DIMENSIONS:
        raise WorkerError("UNSUPPORTED_OPERATION", "metric, k or dimensions outside the allowlist")
    base_frame, query_frame = load(workdir, request, cudf), load(workdir, request, cudf, "input2")
    if len(base_frame) > MAX_VECTORS or k > len(base_frame):
        raise WorkerError("UNSUPPORTED_OPERATION", "too many vectors or k larger than the base set")
    columns = [f"v{n}" for n in range(dimensions)]
    base = base_frame[columns].astype("float32").to_cupy()
    queries = query_frame[columns].astype("float32").to_cupy()
    index = brute_force.build(base, metric=metric)
    distances, neighbors = brute_force.search(index, queries, k)
    distances, neighbors = cupy.asarray(distances), cupy.asarray(neighbors)
    cupy.cuda.runtime.deviceSynchronize()
    count = int(queries.shape[0])
    result = cudf.DataFrame({"q": cupy.repeat(cupy.arange(count, dtype="int64"), k),
                             "rank": cupy.tile(cupy.arange(k, dtype="int64"), count),
                             "neighbor": neighbors.astype("int64").ravel(), "distance": distances.astype("float64").ravel()})
    return {"output": write_table(workdir, request, result), "result": {"queries": count, "k": k}}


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


HANDLERS = {"probe": op_probe, "filter": op_filter, "dedupe_exact": op_dedupe_exact, "profile": op_profile,
            "aggregate": op_aggregate, "jaccard_pairs": op_jaccard_pairs, "cuvs_search": op_cuvs_search,
            "diag_cudf_polars": op_diag_cudf_polars, "diag_dask_cudf": op_diag_dask_cudf, "diag_rmm": op_diag_rmm,
            "diag_cuml_kmeans": op_diag_cuml_kmeans, "diag_cugraph_pagerank": op_diag_cugraph_pagerank}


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
    return {"backend": backend_for(operation), "device": info, "versions": versions(), "synchronized": True,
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
