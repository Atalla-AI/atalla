"""Validation rules, outliers, imbalance, contamination."""

import polars as pl

from ..exceptions import ExecutionError
from ..transforms.tabular import require

RULES = {"not_null", "not_blank", "unique", "min", "max", "min_length",
         "max_length", "allowed", "regex"}


def rule_mask(frame: pl.DataFrame, column: str, rule: str, value=None) -> pl.Series:
    """Boolean series that is True where the row PASSES the rule."""
    require(frame, [column])
    col = pl.col(column)
    expressions = {
        "not_null": lambda: col.is_not_null(),
        "not_blank": lambda: col.cast(pl.String).str.strip_chars().fill_null("") != "",
        "unique": lambda: col.is_first_distinct(),
        "min": lambda: col >= value,
        "max": lambda: col <= value,
        "min_length": lambda: col.str.len_chars() >= value,
        "max_length": lambda: col.str.len_chars() <= value,
        "allowed": lambda: col.is_in(value),
        "regex": lambda: col.str.contains(value),
    }
    if rule not in expressions:
        raise ExecutionError(f"unknown rule {rule!r}; use one of {sorted(RULES)}")
    try:
        return frame.select(expressions[rule]().fill_null(False)).to_series()
    except pl.exceptions.PolarsError as error:
        raise ExecutionError(f"rule {rule} on {column} failed: {error}") from error


def outliers(frame: pl.DataFrame, factor: float = 1.5) -> dict:
    """Interquartile-range outlier counts per numeric column."""
    report = {}
    for series in frame.iter_columns():
        if not series.dtype.is_numeric() or series.name.startswith("__") or not len(series.drop_nulls()):
            continue
        clean = series.drop_nulls()
        if clean.dtype.is_float():
            clean = clean.filter(clean.is_finite())
        if not len(clean):
            continue
        low, high = clean.quantile(0.25), clean.quantile(0.75)
        spread = (high - low) * factor
        count = int(((clean < low - spread) | (clean > high + spread)).sum())
        report[series.name] = {"count": count, "lower": low - spread, "upper": high + spread}
    return report


def imbalance(frame: pl.DataFrame, column: str) -> dict:
    require(frame, [column])
    counts = frame[column].drop_nulls().cast(pl.String).value_counts(sort=True).rows()
    return {
        "classes": [{"value": v, "count": c} for v, c in counts[:50]],
        "class_count": len(counts),
        "majority_to_minority": counts[0][1] / counts[-1][1] if counts else None,
    }


def contamination(frame: pl.DataFrame, text_column: str, split_column: str = "split") -> dict:
    """Count identical normalized texts that appear in more than one split."""
    require(frame, [text_column, split_column])
    shared = (
        frame.select(
            pl.col(text_column).str.to_lowercase().str.replace_all(r"\s+", " ")
            .str.strip_chars().alias("key"),
            pl.col(split_column),
        )
        .drop_nulls()
        .group_by("key")
        .agg(pl.col(split_column).n_unique().alias("splits"))
        .filter(pl.col("splits") > 1)
    )
    return {"leaked_texts": shared.height, "method": "exact match after case/space folding"}
