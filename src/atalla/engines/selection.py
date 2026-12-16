"""Conservative, explicit backend selection. There is no silent fallback."""

import os

from ..capabilities import AVAILABLE, probe_gpu
from ..exceptions import AtallaError, EngineUnavailableError
from . import cudf, rapids

AUTO_GPU_MIN_ROWS = 1_000_000
NATIVE_ENV = "ATALLA_NATIVE_LIBRARY"
NATIVE_SUPPORTED = {"dedupe_exact"}


class Selector:
    def __init__(self, preference: str, allow_cpu_fallback: bool):
        self.preference, self.allow_cpu_fallback = preference, allow_cpu_fallback
        self._cudf = None
        self.worker = None  # RapidsWorker when ATALLA_RAPIDS_PYTHON is configured
        self._worker_state = None  # (usable, reason), probed once per run
        self.native = None  # NativeProvider when ATALLA_NATIVE_LIBRARY is set and verified
        self._native_state = None

    def _gpu(self):
        if self._cudf is None:
            self._cudf = probe_gpu("cudf", smoke_test=True)
        return self._cudf

    def _rapids_worker(self) -> tuple[bool, str | None]:
        """Probe the isolated worker once. Usable only after a real, synchronized GPU smoke operation."""
        if self._worker_state is None:
            if rapids.configured_python() is None:
                self._worker_state = (False, "ATALLA_RAPIDS_PYTHON is not set")
            else:
                worker = rapids.RapidsWorker()
                try:
                    worker.probe()
                    self.worker, self._worker_state = worker, (True, None)
                except AtallaError as error:
                    self._worker_state = (False, f"RAPIDS worker unavailable: {error}")
        return self._worker_state

    def _worker_supports(self, op: str) -> tuple[bool, str | None]:
        """(usable, reason): the worker is up AND has the libraries this step needs."""
        usable, reason = self._rapids_worker()
        if not usable:
            return False, reason
        return rapids.supports(op, self.worker)

    def _native_provider(self) -> tuple[bool, str | None]:
        """Opt-in only (the library path comes from ATALLA_NATIVE_LIBRARY). Every check is fail-closed; nothing is downloaded or searched for."""
        if self._native_state is None:
            try:
                from ..native import NativeUnavailable
                from ..native import loader as native_loader
                from ..native.provider import open_provider
            except ImportError as error:   # NumPy is not a base dependency
                self._native_state = (False, f"native library unavailable: {error.name} is not installed")
                return self._native_state
            try:
                self.native = open_provider(os.environ[NATIVE_ENV], native_loader.APPROVED)
                self._native_state = (True, None)
            except NativeUnavailable as error:
                self._native_state = (False, f"native library unavailable: {error}")
        return self._native_state

    def choose(self, op: str, rows: int) -> tuple[str, str | None]:
        """Return ``(backend, fallback_reason)``."""
        cpu = "duckdb-cpu" if op == "sql" else "polars-cpu"
        if self.preference == "cpu":
            return cpu, None
        if self.preference == "gpu" and op in NATIVE_SUPPORTED and os.environ.get(NATIVE_ENV):
            usable, reason = self._native_provider()   # explicitly requested: no silent switch to another GPU backend
            if usable:
                return "native-sm120-gpu", None
            if not self.allow_cpu_fallback:
                raise EngineUnavailableError(f"{reason}. Set engine.allow_cpu_fallback to run this step on the CPU.")
            return cpu, reason
        if self.preference == "auto":
            if op in rapids.SUPPORTED and rows >= AUTO_GPU_MIN_ROWS and self._worker_supports(op)[0]:
                return "rapids-worker-gpu", None
            if op in cudf.SUPPORTED and rows >= AUTO_GPU_MIN_ROWS and self._gpu().status == AVAILABLE:
                return "cudf-gpu", None
            return cpu, None
        if op in rapids.SUPPORTED and self._worker_supports(op)[0]:
            return "rapids-worker-gpu", None
        if op in cudf.SUPPORTED:
            capability = self._gpu()
            if capability.status == AVAILABLE:
                return "cudf-gpu", None
            reason = f"cuDF {capability.status}: {capability.reason}"
            if rapids.configured_python() is not None:
                reason += f"; {self._worker_supports(op)[1]}"
        elif op in rapids.SUPPORTED:
            reason = f"{op}: {self._worker_supports(op)[1]}"
        else:
            reason = f"{op} has no GPU implementation"
        if not self.allow_cpu_fallback:
            raise EngineUnavailableError(
                f"{reason}. Set engine.allow_cpu_fallback to run this step on the CPU."
            )
        return cpu, reason
