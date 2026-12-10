import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ATALLA_CPU_ONLY", "1")


@pytest.fixture
def tickets(tmp_path):
    (tmp_path / "t.csv").write_text(
        "id,group,message,reply,score\n"
        '1,a,"Mail me at jane@example.com   now",Done,5\n'
        '1,a,"Mail me at jane@example.com   now",Done,5\n'
        '2,a,"Card 4111 1111 1111 1111 was charged",Refunded,\n'
        '3,b,"Login fails",,2\n'
        '4,c,"Export is slow today",Retry,900\n'
    )
    return tmp_path


def spec_for(*steps, path="t.csv", **extra):
    """Linear spec: load -> steps, each ``(id, op, params)``."""
    nodes = [{"id": "load", "op": "load", "params": {"dataset": "src"}}]
    edges = []
    for node_id, op, params in steps:
        edges.append({"source": nodes[-1]["id"], "target": node_id})
        nodes.append({"id": node_id, "op": op, "params": params})
    return {"pipeline_id": "test", "datasets": [{"id": "src", "path": path}],
            "nodes": nodes, "edges": edges, **extra}


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]
