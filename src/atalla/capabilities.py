"""Optional-engine capability registry.

Nothing here imports a GPU library unless ``smoke_test=True`` and CPU-only mode
is off. An installed package is never reported as working GPU computation.
"""

import importlib
import importlib.metadata
import importlib.util
import subprocess
from dataclasses import asdict, dataclass

from .config import cpu_only

AVAILABLE, NOT_INSTALLED, INCOMPATIBLE = "AVAILABLE", "NOT_INSTALLED", "INCOMPATIBLE"
DISABLED, NOT_TESTED, FAILED = "DISABLED", "NOT_TESTED", "FAILED"


@dataclass
class Capability:
    name: str
    status: str
    kind: str
    version: str | None = None
    package_installed: bool = False
    import_ok: bool | None = None
    smoke_test_ok: bool | None = None
    reason: str | None = None
    operations: tuple[str, ...] = ()
    gpu_available: bool | None = None  # None means not probed
    driver_version: str | None = None
    compute_capability: str | None = None

    def as_dict(self) -> dict:
        return {**asdict(self), "operations": list(self.operations)}


CPU_ENGINES = {"duckdb": ("sql",), "polars": ("*",), "pyarrow": ("io",)}
GPU_ENGINES = {
    "cudf": ("filter", "dedupe_exact", "join", "aggregate"),
    "atalla_cuda": ("row_fingerprint", "numeric_quality_scan"),
    "cuvs": (),
}


def _version(name: str) -> str | None:
    for candidate in (name, f"{name}-cu13", name.replace("_", "-")):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _smoke(name: str) -> None:
    module = importlib.import_module(name)
    if name == "cudf":
        assert int(module.Series([1, 2, 3]).sum()) == 6
    elif name == "atalla_cuda":
        module.smoke_test()
    else:
        raise NotImplementedError(f"no smoke test for {name}")


def _device() -> dict:
    """Describe the first GPU through nvidia-smi. Does not initialize CUDA."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        driver, compute = (part.strip() for part in output.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"gpu_available": False}
    return {"gpu_available": True, "driver_version": driver, "compute_capability": compute}


def probe_gpu(name: str, smoke_test: bool = False) -> Capability:
    capability = Capability(name, NOT_TESTED, "gpu", operations=GPU_ENGINES[name])
    capability.package_installed = importlib.util.find_spec(name) is not None
    capability.version = _version(name) if capability.package_installed else None
    if smoke_test and not cpu_only():
        for field, value in _device().items():
            setattr(capability, field, value)
    if cpu_only():
        capability.status, capability.reason = DISABLED, "CPU-only mode is set"
    elif not capability.package_installed:
        capability.status, capability.reason = NOT_INSTALLED, f"{name} is not installed"
    elif smoke_test:
        try:
            _smoke(name)
            capability.status, capability.import_ok, capability.smoke_test_ok = AVAILABLE, True, True
        except ImportError as error:
            capability.status, capability.import_ok = INCOMPATIBLE, False
            capability.reason = str(error)
        except NotImplementedError as error:
            capability.reason = str(error)
        except Exception as error:  # GPU libraries raise many error types
            capability.status, capability.smoke_test_ok = FAILED, False
            capability.reason = f"{type(error).__name__}: {error}"
    else:
        capability.reason = "installed; run the smoke test to verify"
    return capability


def _worker_capability(smoke_test: bool) -> dict:
    """Isolated RAPIDS worker: usable only after a real synchronized probe in the configured interpreter."""
    from .engines import rapids  # local import: keeps this module free of engine imports at load time

    capability = Capability("rapids_worker", NOT_TESTED, "gpu", operations=tuple(sorted(rapids.SUPPORTED)))
    if cpu_only():
        capability.status, capability.reason = DISABLED, "CPU-only mode is set; the worker is never started"
    elif rapids.configured_python() is None:
        capability.status, capability.reason = NOT_INSTALLED, "ATALLA_RAPIDS_PYTHON is not set"
    elif smoke_test:
        worker = rapids.RapidsWorker()
        try:
            response = worker.probe()
            capability.status, capability.import_ok, capability.smoke_test_ok = AVAILABLE, True, True
            device = response["device"]
            capability.gpu_available = True
            capability.compute_capability = device["compute_capability"]
            capability.driver_version = str(device["driver_version"])
            capability.version = (response.get("versions") or {}).get("cudf-cu13")
        except Exception as error:  # report any worker failure as a capability, never raise from doctor
            capability.status, capability.smoke_test_ok = FAILED, False
            capability.reason = str(error)[:300]
    else:
        capability.reason = "configured; run `atalla doctor --smoke` (or the notebook first cell) to verify"
    return capability.as_dict()


def registry(smoke_test: bool = False) -> dict[str, dict]:
    result = {}
    for name, operations in CPU_ENGINES.items():
        version = _version(name)
        result[name] = Capability(
            name, AVAILABLE if version else NOT_INSTALLED, "cpu", version,
            package_installed=bool(version), operations=operations,
        ).as_dict()
    for name in GPU_ENGINES:
        result[name] = probe_gpu(name, smoke_test).as_dict()
    result["rapids_worker"] = _worker_capability(smoke_test)
    result["sirius"] = Capability(
        "sirius", DISABLED if cpu_only() else NOT_TESTED, "gpu",
        reason="needs DuckDB >= 2.0.1 and the sirius extension (experimental)",
        operations=("sql",),
    ).as_dict()
    return result
