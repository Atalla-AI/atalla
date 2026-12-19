"""MCP tools over a real pandas-backed session: typed arguments only, no way to run code or end the session."""

import io
import json
import tempfile
from pathlib import Path

import pytest

from atalla.session import GpuSession, mcp, reference

pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def session():
    with tempfile.TemporaryDirectory(prefix="atm-") as folder:
        root = Path(folder)
        (root / "s.csv").write_text("region,cents\nnorth,1\nsouth,5\nsouth,5\n")
        made = GpuSession.start(root, data_backend="pandas", model_backend="mock", wait_s=60)
        try:
            made.data.load(root / "s.csv", name="s")
            yield made
        finally:
            made.shutdown()


def talk(session, *messages):
    sink = io.StringIO()
    mcp.serve(session, io.StringIO("".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages)), sink)
    return [json.loads(line) for line in sink.getvalue().splitlines()]


def tool(session, name, arguments=None):
    reply = talk(session, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments or {}}})[0]["result"]
    return reply["isError"], json.loads(reply["content"][0]["text"])


def test_handshake_and_a_grounded_call(session):
    replies = talk(session, {"jsonrpc": "2.0", "id": 1, "method": "initialize"}, {"jsonrpc": "2.0", "method": "notifications/initialized"},
                   {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(replies) == 2 and {t["name"] for t in replies[1]["result"]["tools"]} >= {"aggregate", "search_api"}
    target = tool(session, "list_objects")[1]["objects"][0]["id"]
    failed, body = tool(session, "aggregate", {"object": target, "group_by": ["region"], "metrics": {"cents": "sum"}})
    assert not failed and body["rows"][0] == {"region": "south", "cents_sum": 10}


@pytest.mark.parametrize("name,arguments", [
    ("shutdown", {}), ("load", {"path": "/etc/passwd"}), ("release", {"object": "d1-1"}), ("run_cell", {"code": "import os"}),
    ("aggregate", {"object": "d1-1", "metrics": {"cents": "sum"}, "name": "x"}), ("aggregate", {"object": "d1-1", "metrics": "sum"}),
    ("aggregate", {"object": "d1-1", "metrics": {"cents": "__import__"}}), ("profile", {"object": "d9-9"}), ("profile", []),
    ("filter", {"object": "d1-1", "column": "cents", "op": "; drop", "value": 1}), ("search_api", {"query": 7})])
def test_hostile_calls_are_refused_and_nothing_ends(session, name, arguments):
    failed, body = tool(session, name, arguments)
    assert failed and body["code"] in ("BAD_REQUEST", "STALE_HANDLE") and session.status()["state"] == "READY"


def test_bad_input_lines_do_not_stop_the_server(session):
    replies = talk(session, "{oops", "[1]", {"jsonrpc": "2.0", "id": 3, "method": "resources/read"}, {"jsonrpc": "2.0", "id": 4, "method": "ping"})
    assert [r.get("error", {}).get("code") for r in replies] == [-32700, -32700, -32601, None]


def test_reference_describes_only_installed_methods():
    found = reference.search("group and aggregate a dataset")
    assert found["sdk"] and found["hits"][0]["name"] == "session.data.aggregate" and "group_by" in found["hits"][0]["signature"]
    assert reference.search("zzz qqq")["hits"] == []
