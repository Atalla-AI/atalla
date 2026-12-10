"""Canonical, versioned pipeline specification (the source of the JSON Schema)."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetRef(Strict):
    id: Identifier
    path: str
    format: Literal["csv", "jsonl", "parquet", "arrow"] | None = None
    content_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None


class Node(Strict):
    id: Identifier
    op: str
    params: dict[str, Any] = Field(default_factory=dict)


class Edge(Strict):
    source: Identifier
    target: Identifier
    source_port: str = "out"
    target_port: str = "in"


class Engine(Strict):
    preference: Literal["cpu", "gpu", "auto"] = "cpu"
    allow_cpu_fallback: bool = False


class Resources(Strict):
    max_rows: int = Field(default=5_000_000, gt=0)
    max_memory_mb: int = Field(default=2048, ge=128)
    timeout_seconds: int = Field(default=600, gt=0)


class Security(Strict):
    allow_overwrite: bool = False


class ColumnContract(Strict):
    name: str
    dtype: str | None = None


class ValidationRule(Strict):
    column: str
    rule: str
    value: Any = None


class PipelineSpec(Strict):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    pipeline_id: Identifier
    datasets: list[DatasetRef] = Field(min_length=1, max_length=32)
    nodes: list[Node] = Field(min_length=1, max_length=200)
    edges: list[Edge] = Field(default_factory=list, max_length=500)
    engine: Engine = Field(default_factory=Engine)
    resources: Resources = Field(default_factory=Resources)
    security: Security = Field(default_factory=Security)
    expected_schema: list[ColumnContract] = Field(default_factory=list)
    validation_rules: list[ValidationRule] = Field(default_factory=list)
