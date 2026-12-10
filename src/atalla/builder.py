"""Fluent builder that produces a canonical, linear pipeline specification."""

import hashlib
import re
from pathlib import Path

from .core import executor, graph, planner
from .core.schemas import PipelineSpec
from .datasets.ingestion import Dataset
from .exceptions import PipelineValidationError
from .security.paths import resolve_within


class Pipeline:
    def __init__(self, engine: str = "cpu", pipeline_id: str = "pipeline",
                 allow_cpu_fallback: bool = False):
        self.engine, self.pipeline_id = engine, pipeline_id
        self.allow_cpu_fallback = allow_cpu_fallback
        self._dataset: Dataset | None = None
        self._steps: list[tuple[str, dict]] = []
        self._overwrite = False

    def _add(self, op: str, **params) -> "Pipeline":
        self._steps.append((op, {k: v for k, v in params.items() if v is not None}))
        return self

    def load(self, dataset: Dataset):
        self._dataset = dataset
        return self

    def profile(self):
        return self._add("profile")

    def filter(self, column, op, value=None):
        return self._add("filter", column=column, op=op, value=value)

    def aggregate(self, group_by, aggregations):
        return self._add("aggregate", group_by=group_by, aggregations=aggregations)

    def sql(self, query):
        return self._add("sql", query=query)

    def remove_duplicates(self, columns=None):
        return self._add("dedupe_exact", columns=columns)

    def remove_near_duplicates(self, column, threshold=0.8):
        return self._add("dedupe_near", column=column, threshold=threshold)

    def normalize_text(self, columns=None, **options):
        return self._add("normalize_text", columns=columns, **options)

    def detect_pii(self, columns=None):
        return self._add("detect_pii", columns=columns)

    def redact_pii(self, columns=None, mode="mask"):
        return self._add("redact_pii", columns=columns, mode=mode)

    def validate(self, rules=None, on_fail="reject"):
        return self._add("validate", rules=rules or [], on_fail=on_fail)

    def route_review(self, **options):
        return self._add("route_review", **options)

    def sample(self, n=None, fraction=None, seed=0):
        return self._add("sample", n=n, fraction=fraction, seed=seed)

    def split(self, **options):
        return self._add("split", **options)

    def count_tokens(self, column, tokenizer="regex"):
        return self._add("count_tokens", column=column, tokenizer=tokenizer)

    def rag_chunk(self, text_column, **options):
        return self._add("rag_chunk", text_column=text_column, **options)

    def format_sft(self, instruction_column, response_column, **options):
        return self._add("format_sft", instruction_column=instruction_column,
                         response_column=response_column, **options)

    def export(self, path, overwrite=False):
        self._overwrite = self._overwrite or overwrite
        return self._add("export", path=str(path))

    def _workspace(self, workspace) -> Path:
        if workspace:
            return Path(workspace).resolve()
        if self._dataset and self._dataset.path:
            return self._dataset.path.parent
        return Path.cwd()

    def to_spec(self, workspace=None) -> PipelineSpec:
        if self._dataset is None:
            raise PipelineValidationError(["call load(dataset) first"])
        root = self._workspace(workspace)
        dataset = self._dataset
        if dataset.table is not None:
            import pyarrow.parquet

            folder = root / ".atalla"
            folder.mkdir(exist_ok=True)
            staged = folder / "arrow-input.parquet"
            pyarrow.parquet.write_table(dataset.table, staged)
            dataset = Dataset.from_parquet(staged)
        path = resolve_within(root, dataset.path).relative_to(root).as_posix()
        name = re.sub(r"[^A-Za-z0-9_-]", "_", dataset.name)
        name = name if name[:1].isalpha() else f"d_{name}"
        nodes = [{"id": "load", "op": "load", "params": {"dataset": name[:64]}}]
        edges, counts = [], {}
        for op, params in self._steps:
            counts[op] = counts.get(op, 0) + 1
            node_id = op if counts[op] == 1 else f"{op}_{counts[op]}"
            # Exports branch off without changing which node feeds the next step.
            source = next(n["id"] for n in reversed(nodes) if n["op"] != "export")
            edges.append({"source": source, "target": node_id})
            nodes.append({"id": node_id, "op": op, "params": params})
        return graph.parse({
            "pipeline_id": self.pipeline_id,
            "datasets": [{"id": name[:64], "path": path, "format": dataset.format,
                          "content_sha256": dataset.content_sha256()}],
            "nodes": nodes, "edges": edges,
            "engine": {"preference": self.engine, "allow_cpu_fallback": self.allow_cpu_fallback},
            "security": {"allow_overwrite": self._overwrite},
        })

    def plan(self, workspace=None) -> dict:
        return planner.plan(self.to_spec(workspace), self._workspace(workspace))

    def execute(self, workspace=None) -> dict:
        return executor.execute(self.to_spec(workspace), self._workspace(workspace))

    def digest(self, workspace=None) -> str:
        return hashlib.sha256(self.to_spec(workspace).model_dump_json().encode()).hexdigest()
