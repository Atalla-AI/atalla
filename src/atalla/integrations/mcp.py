"""Local stdio MCP server exposing a fixed set of Atalla operations.

All paths are confined to one workspace. There is no shell, Python evaluation or
arbitrary file access.
"""

from pathlib import Path

from ..core import executor, graph, planner
from ..datasets import ingestion, profiling
from ..engines import duckdb_sql
from ..quality.assess import assess
from ..runtime.workspace import Workspace
from . import marimo as marimo_export


def build_server(root: str | Path):
    from mcp.server import MCPServer

    workspace = Workspace(root)
    server = MCPServer("atalla")

    @server.tool()
    def atalla_list_datasets() -> list[dict]:
        """List datasets available in the workspace."""
        return workspace.datasets()

    @server.tool()
    def atalla_profile_dataset(dataset_id: str) -> dict:
        """Column types, missing values and duplicate counts."""
        return profiling.profile(ingestion.read(workspace.dataset_path(dataset_id)))

    @server.tool()
    def atalla_validate_pipeline(pipeline: dict) -> dict:
        """Validate a pipeline specification; returns the execution order."""
        return {"order": graph.validate(graph.parse(pipeline))}

    @server.tool()
    def atalla_plan_pipeline(pipeline: dict) -> dict:
        """Show steps and backends without running."""
        return planner.plan(pipeline, workspace.root)

    @server.tool()
    def atalla_query_dataset(sql: str, max_rows: int = 100) -> dict:
        """One SELECT over workspace datasets (table name = dataset id)."""
        return duckdb_sql.query(sql, workspace.sql_tables(), max_rows=min(max_rows, 1000))

    @server.tool()
    def atalla_prepare_rag_dataset(dataset_id: str, text_column: str, output_name: str,
                                   max_words: int = 200, overlap: int = 40) -> dict:
        """Chunk a text column into a new Parquet file under exports/."""
        path = workspace.dataset_path(dataset_id)
        spec = {
            "pipeline_id": "rag-prepare",
            "datasets": [{"id": "source", "path": path.relative_to(workspace.root).as_posix()}],
            "nodes": [
                {"id": "load", "op": "load", "params": {"dataset": "source"}},
                {"id": "redact", "op": "redact_pii", "params": {}},
                {"id": "chunk", "op": "rag_chunk", "params": {
                    "text_column": text_column, "max_words": max_words, "overlap": overlap}},
                {"id": "export", "op": "export", "params": {"path": f"exports/{output_name}.parquet"}},
            ],
            "edges": [{"source": "load", "target": "redact"}, {"source": "redact", "target": "chunk"},
                      {"source": "chunk", "target": "export"}],
        }
        result = executor.execute(spec, workspace.root)
        return {"chunks": result["final_rows"], "manifest": result["manifest"]}

    @server.tool()
    def atalla_generate_quality_report(dataset_id: str, text_column: str | None = None,
                                       label_column: str | None = None) -> dict:
        """Read-only quality assessment of a dataset."""
        return assess(workspace.dataset_path(dataset_id), label_column, text_column)

    @server.tool()
    def atalla_export_pipeline(pipeline: dict) -> str:
        """Return the pipeline as marimo notebook source."""
        return marimo_export.export(pipeline)

    return server


def serve(root: str | Path) -> None:
    build_server(root).run("stdio")
