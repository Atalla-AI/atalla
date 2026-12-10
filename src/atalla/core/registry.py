"""The closed set of operations a pipeline may use, with typed ports."""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from .schemas import Strict, ValidationRule


class NoParams(Strict):
    pass


class LoadParams(Strict):
    dataset: str


class FilterParams(Strict):
    column: str
    op: Literal["eq", "ne", "gt", "ge", "lt", "le", "contains", "in", "not_null", "is_null"]
    value: Any = None


class JoinParams(Strict):
    on: list[str] = Field(min_length=1)
    how: Literal["inner", "left", "semi", "anti", "full"] = "inner"


class Aggregation(Strict):
    function: Literal["count", "sum", "mean", "min", "max", "n_unique", "median"]
    column: str | None = None
    alias: str | None = None


class AggregateParams(Strict):
    group_by: list[str] = Field(min_length=1)
    aggregations: list[Aggregation] = Field(min_length=1)


class SqlParams(Strict):
    query: str = Field(description="One SELECT over the table named input")


class NormalizeParams(Strict):
    columns: list[str] | None = None
    form: Literal["NFC", "NFKC"] = "NFC"
    lowercase: bool = False
    collapse_whitespace: bool = True


class DedupeParams(Strict):
    columns: list[str] | None = None


class NearDedupeParams(Strict):
    column: str
    threshold: float = Field(default=0.8, ge=0.5, le=1.0)


class EmbeddingDedupeParams(Strict):
    column: str
    threshold: float = Field(default=0.95, ge=0.5, le=1.0)


class DetectPiiParams(Strict):
    columns: list[str] | None = None
    kinds: list[str] | None = None


class RedactParams(DetectPiiParams):
    mode: Literal["mask", "hash", "pseudonymize"] = "mask"
    key_env: str = "ATALLA_REDACTION_KEY"
    vault_path: str | None = None


class ValidateParams(Strict):
    rules: list[ValidationRule] = Field(default_factory=list)
    on_fail: Literal["reject", "fail", "warn"] = "reject"


class ReviewParams(Strict):
    pii: bool = True
    columns: list[str] | None = None
    rules: list[ValidationRule] = Field(default_factory=list)
    mask_content: bool = True


class SampleParams(Strict):
    n: int | None = Field(default=None, gt=0)
    fraction: float | None = Field(default=None, gt=0, le=1)
    seed: int = 0


class SplitParams(Strict):
    train: float = Field(default=0.8, ge=0, le=1)
    validation: float = Field(default=0.1, ge=0, le=1)
    test: float = Field(default=0.1, ge=0, le=1)
    seed: int = 0
    group_columns: list[str] = Field(default_factory=list)
    text_column: str | None = None
    near_threshold: float | None = Field(default=None, ge=0.5, le=1.0)


class TokenParams(Strict):
    column: str
    tokenizer: str = "regex"
    output_column: str = "token_count"


class RagParams(Strict):
    text_column: str
    id_column: str | None = None
    max_words: int = Field(default=200, gt=0, le=4000)
    overlap: int = Field(default=40, ge=0)
    metadata: list[str] = Field(default_factory=list)


class SftParams(Strict):
    instruction_column: str
    response_column: str
    style: Literal["chat", "instruction"] = "chat"
    system_prompt: str | None = None
    keep: list[str] = Field(default_factory=list)


class ExportParams(Strict):
    path: str
    format: Literal["parquet", "jsonl", "csv"] | None = None


@dataclass(frozen=True)
class Operation:
    name: str
    params: type[BaseModel]
    summary: str
    inputs: tuple[str, ...] = ("in",)
    output: str | None = "table"
    experimental: bool = False

    def describe(self) -> dict:
        return {
            "name": self.name, "summary": self.summary,
            "inputs": [{"name": p, "type": "table"} for p in self.inputs],
            "outputs": [{"name": "out", "type": self.output}] if self.output else [],
            "experimental": self.experimental,
            "params_schema": self.params.model_json_schema(),
        }


OPERATIONS: dict[str, Operation] = {
    o.name: o
    for o in (
        Operation("load", LoadParams, "Read a declared dataset", inputs=()),
        Operation("profile", NoParams, "Column statistics and missing values"),
        Operation("filter", FilterParams, "Keep rows matching a condition"),
        Operation("join", JoinParams, "Join two tables on key columns", inputs=("left", "right")),
        Operation("union", NoParams, "Stack two tables with the same columns", inputs=("left", "right")),
        Operation("aggregate", AggregateParams, "Group and summarize"),
        Operation("sql", SqlParams, "Run one restricted DuckDB SELECT"),
        Operation("normalize_text", NormalizeParams, "Unicode and whitespace normalization"),
        Operation("dedupe_exact", DedupeParams, "Remove exact duplicates"),
        Operation("dedupe_near", NearDedupeParams, "Remove lexical near-duplicates (MinHash)"),
        Operation("dedupe_embedding", EmbeddingDedupeParams,
                  "Remove similar rows using a provided embedding column", experimental=True),
        Operation("detect_pii", DetectPiiParams, "Count sensitive-information candidates"),
        Operation("redact_pii", RedactParams, "Redact sensitive-information candidates"),
        Operation("validate", ValidateParams, "Apply acceptance rules (no rules: drop empty records)"),
        Operation("route_review", ReviewParams, "Hold rows for human review"),
        Operation("sample", SampleParams, "Deterministic random sample"),
        Operation("split", SplitParams, "Leakage-aware train/validation/test split"),
        Operation("count_tokens", TokenParams, "Token counts with a named tokenizer"),
        Operation("rag_chunk", RagParams, "Split documents into retrieval chunks"),
        Operation("format_sft", SftParams, "Build instruction or chat records"),
        Operation("export", ExportParams, "Write Parquet, JSONL or CSV", output=None),
    )
}
