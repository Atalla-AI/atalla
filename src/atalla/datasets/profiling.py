"""Schema inspection and column statistics."""

import polars as pl

from ..security.redaction import Redactor


def schema(frame: pl.DataFrame) -> list[dict]:
    return [{"name": n, "dtype": str(t)} for n, t in frame.schema.items()]


def _plain(value):
    return value if isinstance(value, (int, float, str, bool, type(None))) else str(value)


def profile(frame: pl.DataFrame, top: int = 5) -> dict:
    columns = []
    for series in frame.iter_columns():
        info = {
            "name": series.name,
            "dtype": str(series.dtype),
            "nulls": series.null_count(),
            "null_fraction": series.null_count() / frame.height if frame.height else 0.0,
        }
        nested = series.dtype.is_nested() or series.dtype == pl.Object
        if not nested:
            info["distinct"] = series.n_unique()
        if series.dtype.is_numeric():
            info.update(
                min=_plain(series.min()), max=_plain(series.max()),
                mean=_plain(series.mean()), std=_plain(series.std()),
            )
            if series.dtype.is_float():
                info["nan"] = int(series.is_nan().sum() or 0)
                info["infinite"] = int(series.is_infinite().sum() or 0)
        elif series.dtype == pl.String:
            lengths = series.str.len_chars()
            info.update(
                min_length=lengths.min(), max_length=lengths.max(),
                blank=int((series.str.strip_chars() == "").sum() or 0),
            )
            counts = (
                series.drop_nulls().value_counts(sort=True).head(top).rows()
            )
            # Reports are shared; sensitive-looking candidates are masked (counts stay exact).
            mask = Redactor("mask").redact
            info["top_values"] = [{"value": mask(v)[:80], "count": c} for v, c in counts]
        columns.append(info)
    return {
        "rows": frame.height,
        "columns": len(columns),
        "estimated_bytes": frame.estimated_size(),
        "duplicate_rows": frame.height - frame.unique().height if columns else 0,
        "column_stats": columns,
    }
