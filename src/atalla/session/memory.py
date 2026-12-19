"""Admission control for one GPU shared by a model server and a data worker.

Neither vLLM's ``gpu_memory_utilization`` nor an RMM pool limit bounds the whole device, so the session keeps its own ledger: a share for the
model, a share for data work and a headroom that no job may plan into. Estimates are deliberately conservative; a refused job changes nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .protocol import SessionError

GIB = 1024  # MiB


@dataclass(frozen=True)
class Budget:
    total_mib: int
    model_mib: int
    data_mib: int

    @property
    def headroom_mib(self) -> int:
        return self.total_mib - self.model_mib - self.data_mib

    @classmethod
    def plan(cls, total_mib: int, model_fraction: float = 0.45, data_gib: float = 35.0, min_headroom_gib: float = 8.0) -> Budget:
        if not 0 < model_fraction <= 0.5:
            raise SessionError("BAD_REQUEST", "the model share must be in (0, 0.5]")
        model = int(total_mib * model_fraction)
        data = min(int(data_gib * GIB), total_mib - model - int(min_headroom_gib * GIB))
        if data < GIB:
            raise SessionError("OUT_OF_BUDGET", f"a {total_mib} MiB GPU leaves less than 1 GiB for data beside the model and headroom")
        return cls(total_mib, model, data)

    def admit_data(self, estimate_mib: int, data_used_mib: int, gpu_free_mib: int) -> None:
        if data_used_mib + estimate_mib > self.data_mib:
            raise SessionError("OUT_OF_BUDGET", f"the job needs about {estimate_mib} MiB; {self.data_mib - data_used_mib} MiB of the data share is free")
        if estimate_mib > gpu_free_mib - min(self.headroom_mib, gpu_free_mib // 4):
            raise SessionError("OUT_OF_BUDGET", f"the job needs about {estimate_mib} MiB; the GPU has {gpu_free_mib} MiB free")

    def admit_model(self, gpu_free_mib: int) -> None:
        if gpu_free_mib < self.model_mib + 2 * GIB:
            raise SessionError("OUT_OF_BUDGET", f"the model share is {self.model_mib} MiB plus 2 GiB; the GPU has {gpu_free_mib} MiB free")

    def as_dict(self) -> dict:
        return {**asdict(self), "headroom_mib": self.headroom_mib}
