import ast
import asyncio
import json
import subprocess
import sys

import pytest

from atalla.integrations import marimo
from conftest import spec_for


def test_marimo_export_is_valid_and_inert(tmp_path):
    spec = spec_for(("s", "sql", {"query": "select '\"\"\" \\\\ ''x' as v from input"}))
    source = marimo.export(spec)
    ast.parse(source)
    notebook = tmp_path / "n.py"
    notebook.write_text(source)
    check = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(notebook)],
                           capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr
    run = subprocess.run([sys.executable, str(notebook)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert not (tmp_path / "runs").exists(), "opening the notebook must not run the pipeline"


def test_mcp_tools(tmp_path):
    pytest.importorskip("mcp")
    from mcp import Client

    from atalla.integrations.mcp import build_server

    server = build_server(tmp_path)
    (tmp_path / "datasets/d.csv").write_text("text\nmail a@b.com please\n")

    async def go():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            result = await client.call_tool("atalla_query_dataset", {"sql": "select count(*) from d"})
            refused = await client.call_tool("atalla_query_dataset", {"sql": "drop table d"})
            return names, result, refused

    names, result, refused = asyncio.run(go())
    assert len(names) == 8 and all(n.startswith("atalla_") for n in names)
    assert not result.is_error and "duckdb-cpu" in json.dumps(result.model_dump(mode="json"))
    assert refused.is_error
