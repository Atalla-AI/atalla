"""Describe what a run would do without doing it."""

from pathlib import Path

from ..engines.selection import Selector
from ..exceptions import AtallaError
from ..security.paths import resolve_within
from . import graph
from .schemas import PipelineSpec


def plan(spec: PipelineSpec | dict, workspace: str | Path) -> dict:
    if isinstance(spec, dict):
        spec = graph.parse(spec)
    order = graph.validate(spec)
    nodes = {n.id: n for n in spec.nodes}
    selector = Selector(spec.engine.preference, spec.engine.allow_cpu_fallback)
    steps, problems = [], []
    for position, node_id in enumerate(order, 1):
        op = nodes[node_id].op
        try:
            backend, reason = selector.choose(op, 0)
        except AtallaError as error:
            backend, reason = None, str(error)
            problems.append(f"{node_id}: {error}")
        steps.append({"step": position, "node_id": node_id, "op": op,
                      "backend": backend, "note": reason})
    datasets = []
    for reference in spec.datasets:
        path = resolve_within(workspace, reference.path)
        exists = path.is_file()
        if not exists:
            problems.append(f"dataset not found: {reference.path}")
        datasets.append({"id": reference.id, "path": reference.path, "exists": exists,
                         "bytes": path.stat().st_size if exists else None})
    return {"pipeline_id": spec.pipeline_id, "steps": steps, "datasets": datasets,
            "runnable": not problems, "problems": problems}
