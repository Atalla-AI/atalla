"""EXPERIMENTAL RAPIDS cuDF backend. Not yet run on a GPU by this project.

cuDF is imported only inside these functions.
"""

from ..transforms.tabular import ROW_ID

SUPPORTED = {"filter", "dedupe_exact"}


def _to_gpu(frame):
    import cudf

    return cudf.DataFrame.from_arrow(frame.to_arrow())


def dedupe_exact(frame, columns=None):
    """First occurrence per key; same ``(kept, rejected)`` contract as the CPU code."""
    import polars as pl

    subset = columns or [c for c in frame.columns if c != ROW_ID]
    gpu = _to_gpu(frame.with_row_index("__pos"))
    kept = gpu.drop_duplicates(subset=subset, keep="first")["__pos"].to_arrow()
    mask = pl.int_range(frame.height, eager=True).is_in(pl.from_arrow(kept).cast(pl.Int64).implode())
    return frame.filter(mask), frame.filter(~mask)


def filter_rows(frame, column: str, op: str, value=None):
    import polars as pl

    series = _to_gpu(frame.select(column))[column]
    operations = {
        "eq": lambda: series == value, "ne": lambda: series != value,
        "gt": lambda: series > value, "ge": lambda: series >= value,
        "lt": lambda: series < value, "le": lambda: series <= value,
        "not_null": series.notnull, "is_null": series.isnull,
    }
    if op not in operations:
        raise NotImplementedError(f"cuDF backend does not support {op!r}")
    mask = pl.from_arrow(operations[op]().fillna(False).to_arrow())
    return frame.filter(mask), frame.filter(~mask)
