"""Native fingerprint / numeric-scan calls and an exact-dedupe step built on them.

The 64-bit fingerprint can collide, so it is only a prefilter: rows whose fingerprints are unique are certainly distinct, and rows that share a
fingerprint are re-compared on their ACTUAL values by Polars before anything is dropped. A collision can therefore never delete a distinct row.
Memory comes from an adapter: ``CupyMemory`` for a real device library, ``HostMemory`` only for a host (CPU reference) build used in tests.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from ..exceptions import AtallaError, ExecutionError
from .loader import NativeLibrary, NativeUnavailable

TYPE_CODES = {"int32": 0, "int64": 1, "uint32": 2, "uint64": 3, "float32": 4, "float64": 5}
MAX_COLUMNS = 64
SUMMARY_FIELDS = ("rows", "nulls", "nans", "positive_infinities", "negative_infinities", "below_minimum", "above_maximum")


class NativeError(AtallaError):
    """The library returned a non-zero status."""


class _Column(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("validity", ctypes.c_void_p), ("offset", ctypes.c_int64), ("length", ctypes.c_int64), ("type", ctypes.c_int32)]


class _Summary(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in SUMMARY_FIELDS]


class HostMemory:
    """Host buffers, for a library built with ``memory_space="host"`` (the CPU reference). Never use with a device library."""

    def put(self, array: np.ndarray):
        array = np.ascontiguousarray(array)
        return array, array.ctypes.data

    def empty_u64(self, n: int):
        array = np.zeros(n, dtype=np.uint64)
        return array, array.ctypes.data

    def fetch(self, handle) -> np.ndarray:
        return np.array(handle, copy=True)

    def synchronize(self) -> None:
        return None


class CupyMemory:
    """Device buffers through CuPy (imported lazily, only when this class is constructed)."""

    def __init__(self):
        try:
            import cupy
        except ImportError as error:
            raise NativeUnavailable("CuPy is required for device memory") from error
        self._cp = cupy

    def put(self, array: np.ndarray):
        device = self._cp.asarray(np.ascontiguousarray(array))
        return device, int(device.data.ptr)

    def empty_u64(self, n: int):
        device = self._cp.zeros(n, dtype=self._cp.uint64)
        return device, int(device.data.ptr)

    def fetch(self, handle) -> np.ndarray:
        return self._cp.asnumpy(handle)

    def synchronize(self) -> None:
        self._cp.cuda.runtime.deviceSynchronize()


@dataclass
class ColumnData:
    values: np.ndarray
    valid: np.ndarray | None = None  # boolean, True = valid


def _prepare(columns: list[ColumnData], memory, keep: list):
    structs = (_Column * len(columns))()
    for i, column in enumerate(columns):
        name = column.values.dtype.name
        if name not in TYPE_CODES:
            raise ExecutionError(f"native kernels support int32/int64/uint32/uint64/float32/float64, not {name}")
        values, pointer = memory.put(column.values)
        validity_pointer = None
        if column.valid is not None:
            bitmap, validity_pointer = memory.put(np.packbits(column.valid.astype(bool), bitorder="little"))
            keep.append(bitmap)
        keep.append(values)
        structs[i] = _Column(pointer, validity_pointer, 0, len(column.values), TYPE_CODES[name])
    return structs


def _check(library: NativeLibrary, status: int) -> None:
    if status != 0:
        library.cdll.atalla_last_error.restype = ctypes.c_char_p
        message = library.cdll.atalla_last_error()
        raise NativeError(f"native call failed ({status}): {(message or b'').decode('utf-8', 'replace')[:200]}")


def row_fingerprint(library: NativeLibrary, columns: list[ColumnData], memory) -> np.ndarray:
    if not 1 <= len(columns) <= MAX_COLUMNS:
        raise ExecutionError(f"between 1 and {MAX_COLUMNS} columns are required")
    rows = len(columns[0].values)
    if any(len(c.values) != rows or (c.valid is not None and len(c.valid) != rows) for c in columns):
        raise ExecutionError("all columns must have the same length")
    if rows == 0:
        return np.zeros(0, dtype=np.uint64)
    keep: list = []
    structs = _prepare(columns, memory, keep)
    out, out_pointer = memory.empty_u64(rows)
    fn = library.cdll.atalla_row_fingerprint
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    status = fn(ctypes.addressof(structs), len(columns), out_pointer, None)
    memory.synchronize()  # the fingerprint call returns before the kernel finishes: keep buffers alive and synchronize before reading
    _check(library, status)
    result = memory.fetch(out)
    del keep
    return result


def numeric_scan(library: NativeLibrary, column: ColumnData, minimum: float, maximum: float, memory) -> dict[str, int]:
    if column.valid is not None and len(column.valid) != len(column.values):
        raise ExecutionError("the validity mask and the values must have the same length")   # native code reads one bit per value
    keep: list = []
    structs = _prepare([column], memory, keep)
    summary = _Summary()
    fn = library.cdll.atalla_numeric_quality_scan
    fn.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    status = fn(ctypes.addressof(structs), minimum, maximum, ctypes.addressof(summary), None)
    memory.synchronize()
    _check(library, status)
    return {name: int(getattr(summary, name)) for name in SUMMARY_FIELDS}


def _polars_columns(frame, subset: list[str]) -> list[ColumnData]:
    import polars as pl

    allowed = {pl.Int32: "int32", pl.Int64: "int64", pl.UInt32: "uint32", pl.UInt64: "uint64", pl.Float32: "float32", pl.Float64: "float64"}
    out = []
    for name in subset:
        dtype = frame.schema[name]
        if dtype not in allowed:
            raise ExecutionError(f"native dedupe supports 32/64-bit numeric columns only; {name!r} is {dtype}")
        series = frame[name]
        valid = series.is_not_null().to_numpy() if series.null_count() else None
        values = series.fill_null(0).to_numpy().astype(allowed[dtype], copy=False)
        out.append(ColumnData(values, valid))
    return out


def dedupe_exact(frame, columns: list[str] | None, library: NativeLibrary, memory):
    """Keep the first occurrence. Returns ``(kept, rejected)`` exactly like the CPU implementation."""
    import polars as pl

    from ..transforms import tabular
    from ..transforms.tabular import ROW_ID

    subset = columns or [c for c in frame.columns if c != ROW_ID]
    tabular.require(frame, subset)
    if frame.height == 0:
        return frame, frame
    fingerprints = row_fingerprint(library, _polars_columns(frame, subset), memory)
    fp = pl.Series("fp", fingerprints)
    shared = fp.is_duplicated().to_numpy()                      # same fingerprint as another row: a duplicate CANDIDATE
    first = np.ones(frame.height, dtype=bool)
    if shared.any():
        index = np.flatnonzero(shared)
        candidates = frame[index.tolist()]
        exact = candidates.select(pl.struct(subset).is_first_distinct()).to_series().to_numpy()   # compare the ACTUAL values
        first[index] = exact
    mask = pl.Series(first)
    return frame.filter(mask), frame.filter(~mask)
