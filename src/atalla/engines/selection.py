"""Conservative, explicit backend selection. There is no silent fallback."""

from ..capabilities import AVAILABLE, probe_gpu
from ..exceptions import EngineUnavailableError
from . import cudf

AUTO_GPU_MIN_ROWS = 1_000_000


class Selector:
    def __init__(self, preference: str, allow_cpu_fallback: bool):
        self.preference, self.allow_cpu_fallback = preference, allow_cpu_fallback
        self._cudf = None

    def _gpu(self):
        if self._cudf is None:
            self._cudf = probe_gpu("cudf", smoke_test=True)
        return self._cudf

    def choose(self, op: str, rows: int) -> tuple[str, str | None]:
        """Return ``(backend, fallback_reason)``."""
        cpu = "duckdb-cpu" if op == "sql" else "polars-cpu"
        if self.preference == "cpu":
            return cpu, None
        if self.preference == "auto":
            if op in cudf.SUPPORTED and rows >= AUTO_GPU_MIN_ROWS and self._gpu().status == AVAILABLE:
                return "cudf-gpu", None
            return cpu, None
        if op in cudf.SUPPORTED:
            capability = self._gpu()
            if capability.status == AVAILABLE:
                return "cudf-gpu", None
            reason = f"cuDF {capability.status}: {capability.reason}"
        else:
            reason = f"{op} has no GPU implementation"
        if not self.allow_cpu_fallback:
            raise EngineUnavailableError(
                f"{reason}. Set engine.allow_cpu_fallback to run this step on the CPU."
            )
        return cpu, reason
