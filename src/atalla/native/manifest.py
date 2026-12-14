"""Derive an approved-manifest *candidate* from a library's own bytes. A candidate becomes an approval only when a reviewed release adds it to
``loader.APPROVED``; generating one is not trust. The ABI is supplied by the caller because it can only be observed by loading the library."""

from __future__ import annotations

import hashlib
from pathlib import Path

from . import elf
from .loader import REQUIRED_SYMBOLS, NativeManifest


def from_library(path, *, name: str, abi: int, source_commit: str, sm: tuple[str, ...] = ("sm_120",), memory_space: str = "device",
                 status: str = "EXPERIMENTAL") -> NativeManifest:
    data = Path(path).read_bytes()
    info = elf.inspect(data)
    if info.machine != "x86_64":
        raise ValueError(f"unsupported machine {info.machine}")
    if info.rpath:
        raise ValueError("a library with RPATH/RUNPATH cannot be approved")
    missing = sorted(set(REQUIRED_SYMBOLS) - info.exports)
    if missing:
        raise ValueError(f"missing exported symbols: {', '.join(missing)}")
    return NativeManifest(name=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), abi=abi, sm=sm, memory_space=memory_space,
                          glibc_max=info.glibc_max or (2, 34), allowed_needed=tuple(sorted(info.needed)), symbols=REQUIRED_SYMBOLS,
                          source_commit=source_commit, status=status)
