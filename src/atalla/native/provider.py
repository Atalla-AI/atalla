"""Ties a verified library to the right memory adapter. Device libraries get CuPy memory; host (CPU reference) libraries get host memory."""

from __future__ import annotations

from pathlib import Path

from .loader import NativeLibrary, NativeManifest, NativeUnavailable, load
from .ops import CupyMemory, HostMemory


class NativeProvider:
    def __init__(self, library: NativeLibrary, memory):
        self.library, self.memory = library, memory

    def identity(self) -> dict:
        m = self.library.manifest
        return {"name": m.name, "sha256": m.sha256, "abi": m.abi, "sm": list(m.sm), "memory_space": m.memory_space, "source_commit": m.source_commit,
                "status": m.status}


def _capability() -> tuple[int, int] | None:
    try:
        import cupy
    except ImportError:
        return None
    major, minor = divmod(int(cupy.cuda.Device().compute_capability), 10)
    return (major, minor)


def open_provider(path, approved: tuple[NativeManifest, ...]) -> NativeProvider:
    candidates = [m for m in approved]
    hosts = {m.memory_space for m in candidates}
    if not candidates:
        raise NativeUnavailable("no native artifact is approved in this SDK build")
    # Try the device capability only when a device artifact is approved; a host artifact never touches CuPy.
    capability = _capability() if "device" in hosts else None
    library = load(Path(path), approved, device_capability=capability)
    return NativeProvider(library, CupyMemory() if library.manifest.memory_space == "device" else HostMemory())
