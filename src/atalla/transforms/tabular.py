"""Filtering, joins, aggregation, normalization, deduplication, sampling, splits."""

import hashlib
import random
import re
import unicodedata

import polars as pl

from ..exceptions import ExecutionError

ROW_ID = "__atalla_row_id"


def require(frame: pl.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ExecutionError(
            f"unknown column(s) {missing}; available: "
            f"{[c for c in frame.columns if c != ROW_ID]}"
        )


def text_columns(frame: pl.DataFrame, columns: list[str] | None) -> list[str]:
    if columns:
        require(frame, columns)
        wrong = [c for c in columns if frame.schema[c] != pl.String]
        if wrong:
            raise ExecutionError(f"column(s) {wrong} are not text")
        return columns
    return [c for c, t in frame.schema.items() if t == pl.String and c != ROW_ID]


def predicate(column: str, op: str, value) -> pl.Expr:
    col = pl.col(column)
    simple = {
        "eq": lambda: col == value, "ne": lambda: col != value,
        "gt": lambda: col > value, "ge": lambda: col >= value,
        "lt": lambda: col < value, "le": lambda: col <= value,
        "contains": lambda: col.str.contains(str(value), literal=True),
        "in": lambda: col.is_in(value if isinstance(value, list) else [value]),
        "not_null": col.is_not_null, "is_null": col.is_null,
    }
    if op not in simple:
        raise ExecutionError(f"unknown filter operator {op!r}")
    return simple[op]()


def filter_rows(frame, column: str, op: str, value=None):
    """Return ``(kept, rejected)``; a null comparison counts as rejected."""
    require(frame, [column])
    try:
        mask = frame.select(predicate(column, op, value).fill_null(False)).to_series()
    except pl.exceptions.PolarsError as error:
        raise ExecutionError(f"filter {column} {op} {value!r} failed: {error}") from error
    return frame.filter(mask), frame.filter(~mask)


def _normalize(value: str, form: str, lowercase: bool, collapse: bool) -> str:
    value = unicodedata.normalize(form, value)
    value = "".join(ch for ch in value if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    if collapse:
        value = re.sub(r"[ \t\r\f\v]+", " ", value)
        value = re.sub(r" ?\n[ \n]*", "\n", value)
    value = value.strip()
    return value.lower() if lowercase else value


def normalize_text(frame, columns=None, form="NFC", lowercase=False, collapse=True):
    return frame.with_columns(
        pl.col(c).map_elements(
            lambda v: _normalize(v, form, lowercase, collapse), return_dtype=pl.String
        )
        for c in text_columns(frame, columns)
    )


def dedupe_exact(frame, columns=None):
    """Keep the first occurrence. Returns ``(kept, rejected)``."""
    subset = columns or [c for c in frame.columns if c != ROW_ID]
    require(frame, subset)
    first = frame.select(pl.struct(subset).is_first_distinct()).to_series()
    return frame.filter(first), frame.filter(~first)


def join(left, right, on: list[str], how: str = "inner", max_rows: int = 5_000_000):
    require(left, on)
    require(right, on)
    if how not in {"inner", "left", "semi", "anti", "full"}:
        raise ExecutionError(f"unsupported join type {how!r}")
    right = right.drop(ROW_ID, strict=False)
    # Estimate the output first so a many-to-many key cannot exhaust memory.
    if how in {"inner", "left", "full"}:
        sizes = (
            left.group_by(on).len().join(right.group_by(on).len(), on=on, suffix="_r")
        )
        estimate = sizes.select((pl.col("len") * pl.col("len_r")).sum()).item() or 0
        if estimate > max_rows:
            raise ExecutionError(f"join would produce about {estimate} rows (limit {max_rows})")
    return left.drop(ROW_ID, strict=False).join(
        right, on=on, how=how, coalesce=True, maintain_order="left"
    )


def aggregate(frame, group_by: list[str], aggregations: list[dict]):
    require(frame, group_by + [a["column"] for a in aggregations if a["function"] != "count"])
    functions = {"sum", "mean", "min", "max", "n_unique", "median"}
    expressions = []
    for item in aggregations:
        function, column = item["function"], item.get("column")
        if function == "count":
            expressions.append(pl.len().alias(item.get("alias") or "count"))
        elif function in functions:
            alias = item.get("alias") or f"{column}_{function}"
            expressions.append(getattr(pl.col(column), function)().alias(alias))
        else:
            raise ExecutionError(f"unsupported aggregation {function!r}")
    return frame.group_by(group_by, maintain_order=True).agg(expressions)


def sample(frame, n: int | None = None, fraction: float | None = None, seed: int = 0):
    if (n is None) == (fraction is None):
        raise ExecutionError("give exactly one of n or fraction")
    count = min(frame.height, n if n is not None else round(frame.height * fraction))
    chosen = sorted(random.Random(seed).sample(range(frame.height), count))
    return frame[chosen]


class _Union:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def split(frame, fractions: dict[str, float], seed: int = 0, group_columns=None,
          text_column=None, near_pairs=None):
    """Add a ``split`` column; related rows always land in the same split.

    Rows are related when they share any ``group_columns`` value, have the same
    normalized ``text_column``, or appear in ``near_pairs``. A component's split
    depends only on the seed and its content, so reruns are identical.
    """
    if not fractions or abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ExecutionError("split fractions must sum to 1")
    union = _Union(frame.height)
    keys = []
    for column in group_columns or []:
        require(frame, [column])
        keys.append(frame[column].to_list())
    if text_column:
        require(frame, [text_column])
        keys.append(
            [None if v is None else _normalize(v, "NFKC", True, True)
             for v in frame[text_column].to_list()]
        )
    for values in keys:
        seen = {}
        for index, value in enumerate(values):
            if value is not None:
                union.union(index, seen.setdefault(value, index))
    for a, b in near_pairs or []:
        union.union(a, b)
    content = frame.drop(ROW_ID, strict=False)
    signatures = {}
    for index, row in enumerate(content.iter_rows()):
        root = union.find(index)
        digest = hashlib.sha256(repr(row).encode()).hexdigest()
        signatures[root] = min(signatures.get(root, digest), digest)
    # Walk components in seeded hash order and fill each split up to its target.
    order = sorted(
        signatures, key=lambda r: hashlib.sha256(f"{seed}:{signatures[r]}".encode()).digest()
    )
    sizes = {}
    for index in range(frame.height):
        root = union.find(index)
        sizes[root] = sizes.get(root, 0) + 1
    names = list(fractions)
    assigned, filled, current = {}, 0, 0
    boundary = fractions[names[0]] * frame.height
    for root in order:
        while current < len(names) - 1 and filled + sizes[root] / 2 > boundary:
            current += 1
            boundary += fractions[names[current]] * frame.height
        assigned[root] = names[current]
        filled += sizes[root]
    labels = [assigned[union.find(i)] for i in range(frame.height)]
    return frame.with_columns(pl.Series("split", labels, dtype=pl.String))
