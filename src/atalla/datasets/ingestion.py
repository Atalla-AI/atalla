"""CSV, JSONL, Parquet and Arrow ingestion."""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from ..artifacts.manifest import sha256_file
from ..exceptions import IngestionError

FORMATS = {
    ".csv": "csv",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".arrow": "arrow",
    ".feather": "arrow",
}


def detect_format(path: Path) -> str:
    try:
        return FORMATS[path.suffix.lower()]
    except KeyError:
        raise IngestionError(
            f"unsupported file type {path.suffix!r}; use one of {sorted(FORMATS)}"
        ) from None


def scan(path: str | Path, fmt: str | None = None) -> pl.LazyFrame:
    path = Path(path)
    fmt = fmt or detect_format(path)
    if not path.is_file():
        raise IngestionError(f"dataset file not found: {path}")
    if fmt == "csv":
        return pl.scan_csv(path, infer_schema_length=10_000)
    if fmt == "jsonl":
        return pl.scan_ndjson(path, infer_schema_length=10_000)
    if fmt == "parquet":
        return pl.scan_parquet(path)
    if fmt == "arrow":
        return pl.scan_ipc(path)
    raise IngestionError(f"unknown format {fmt!r}")


def read(path: str | Path, fmt: str | None = None, limit: int | None = None) -> pl.DataFrame:
    try:
        frame = scan(path, fmt)
        return (frame.head(limit) if limit is not None else frame).collect()
    except pl.exceptions.PolarsError as error:
        raise IngestionError(f"could not read {Path(path).name}: {error}") from error


@dataclass(frozen=True)
class Dataset:
    """A file-backed dataset, or an in-memory Arrow table."""

    name: str
    path: Path | None = None
    format: str | None = None
    table: object | None = None

    @classmethod
    def _from_file(cls, path: str | Path, fmt: str) -> "Dataset":
        file = Path(path).resolve()
        if not file.is_file():
            raise IngestionError(f"dataset file not found: {path}")
        return cls(name=file.stem, path=file, format=fmt)

    @classmethod
    def from_csv(cls, path):
        return cls._from_file(path, "csv")

    @classmethod
    def from_jsonl(cls, path):
        return cls._from_file(path, "jsonl")

    @classmethod
    def from_parquet(cls, path):
        return cls._from_file(path, "parquet")

    @classmethod
    def from_file(cls, path):
        return cls._from_file(path, detect_format(Path(path)))

    @classmethod
    def from_arrow(cls, table, name: str = "arrow_table"):
        return cls(name=name, table=table, format="arrow")

    def to_polars(self) -> pl.DataFrame:
        if self.table is not None:
            return pl.from_arrow(self.table)
        return read(self.path, self.format)

    def to_arrow(self):
        return self.table if self.table is not None else self.to_polars().to_arrow()

    def content_sha256(self) -> str | None:
        return sha256_file(self.path) if self.path else None
