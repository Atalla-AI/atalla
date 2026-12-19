"""The long-lived RAPIDS process. It is started by the supervisor with the trusted overlay at the front of ``sys.path``; it must never be
imported into the notebook kernel or the model process, whose package set is different."""

from __future__ import annotations

import json
import os
import sys

from . import worker_base
from .data_ops import Store

ENTRY_METHODS = ("load", "deduplicate", "filter", "join", "train_classifier", "vector_index")
READ_METHODS = ("profile", "sample", "predict", "search", "release", "checkpoint", "restore", "estimate_load_mib",
                "estimate_join_mib")


def frames_for(config: dict):
    """(dataframe module, is it a GPU backend, versions)."""
    if config["backend"] == "pandas":   # CPU tests only; never reported as GPU evidence
        import pandas

        return pandas, False, {"pandas": pandas.__version__}
    from ..engines.rapids_worker import preload_nvidia_libs

    preload_nvidia_libs()
    import rmm

    # a bounded pool, set before anything allocates on the device and never re-initialised while objects live
    rmm.reinitialize(pool_allocator=True, initial_pool_size=1 << 30, maximum_pool_size=(config["data_mib"] >> 3 << 3) * 2**20)
    import cudf
    import cupy
    import cuml
    from rmm.allocators.cupy import rmm_cupy_allocator

    cupy.cuda.set_allocator(rmm_cupy_allocator)
    return cudf, True, {"cudf": cudf.__version__, "cuml": cuml.__version__, "rmm": rmm.__version__,
                        "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()}


def handlers(store: Store, versions: dict) -> dict:
    def call(args: dict, emit) -> dict:
        method, params = args.get("method"), dict(args.get("params") or {})
        if method == "aggregate":
            entry, rows = store.aggregate(**params)
            return {"object": entry.describe(), "rows": rows}
        if method in ENTRY_METHODS:
            return {"object": getattr(store, method)(**params).describe()}
        if method in READ_METHODS:
            return {"result": getattr(store, method)(**params)}
        raise worker_base.SessionError("BAD_REQUEST", f"unknown data method {method!r}")

    def state(args: dict, emit) -> dict:
        return {"objects": store.list(), "used_mib": store.used_mib(), "reads": store.reads, "pid": os.getpid(),
                "generation": store.generation, "versions": versions, "backend": "rapids" if store.gpu else "pandas"}

    return {"call": call, "state": state}


def main(argv: list[str]) -> None:
    source, out = worker_base.channel()
    config = json.loads(argv[0])
    frames, gpu, versions = frames_for(config)
    store = Store(frames, config["generation"], config["roots"], gpu)
    worker_base.serve(source, out, handlers(store, versions), ready={"versions": versions, "pid": os.getpid()})


if __name__ == "__main__":
    main(sys.argv[1:])
