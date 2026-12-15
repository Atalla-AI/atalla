"""Deterministic graph validation and topological ordering."""

import heapq
from pathlib import PurePosixPath

from pydantic import ValidationError

from ..exceptions import PipelineValidationError
from ..quality.checks import RULES
from .registry import OPERATIONS
from .schemas import PipelineSpec


def parse(data: dict) -> PipelineSpec:
    try:
        return PipelineSpec.model_validate(data)
    except ValidationError as error:
        raise PipelineValidationError(
            [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]
        ) from error


def _relative(path: str) -> bool:
    pure = PurePosixPath(path)
    return bool(path) and not pure.is_absolute() and ".." not in pure.parts and "\\" not in path


def check_safety(spec: PipelineSpec) -> None:
    """The part of validation that must hold even for a saved DRAFT: no path leaves the workspace and no unknown rule is stored.
    (Full validation, including connections, still happens before a plan or run.)"""
    problems = [f"dataset {d.id!r}: path must be relative, inside the workspace" for d in spec.datasets if not _relative(d.path)]
    problems += [f"unknown validation rule {r.rule!r}" for r in spec.validation_rules if r.rule not in RULES]
    for node in spec.nodes:
        for key in ("path", "vault_path"):
            value = node.params.get(key) if isinstance(node.params, dict) else None
            if value and not (isinstance(value, str) and _relative(value)):
                problems.append(f"{node.id}: {key} must be relative, inside the workspace")
    if problems:
        raise PipelineValidationError(problems)


def topological_order(spec: PipelineSpec) -> list[str]:
    """Kahn's algorithm; ties break by node id so the order is stable."""
    waiting = {n.id: 0 for n in spec.nodes}
    children: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    for edge in spec.edges:
        if edge.source in children and edge.target in waiting:
            children[edge.source].append(edge.target)
            waiting[edge.target] += 1
    ready = [i for i, count in waiting.items() if not count]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for child in children[node]:
            waiting[child] -= 1
            if not waiting[child]:
                heapq.heappush(ready, child)
    if len(order) != len(waiting):
        cycle = sorted(i for i, count in waiting.items() if count)
        raise PipelineValidationError([f"cycle involving nodes {cycle}"])
    return order


def validate(spec: PipelineSpec) -> list[str]:
    """Return the execution order, or raise with every problem found."""
    problems: list[str] = []
    datasets = {d.id for d in spec.datasets}
    if len(datasets) != len(spec.datasets):
        problems.append("dataset ids must be unique")
    nodes = {}
    for node in spec.nodes:
        if node.id in nodes:
            problems.append(f"duplicate node id {node.id!r}")
        nodes[node.id] = node
        operation = OPERATIONS.get(node.op)
        if operation is None:
            problems.append(f"{node.id}: unsupported operation {node.op!r}")
            continue
        try:
            params = operation.params.model_validate(node.params)
        except ValidationError as error:
            problems += [
                f"{node.id}.{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            ]
            continue
        if node.op == "load" and params.dataset not in datasets:
            problems.append(f"{node.id}: unknown dataset {params.dataset!r}")
        if node.op == "export" and not _relative(params.path):
            problems.append(f"{node.id}: export path must be relative, inside the workspace")
        if node.op == "redact_pii" and params.vault_path and not _relative(params.vault_path):
            problems.append(f"{node.id}: vault path must be relative, inside the workspace")
        for rule in getattr(params, "rules", []):
            if rule.rule not in RULES:
                problems.append(f"{node.id}: unknown rule {rule.rule!r}")
    for rule in spec.validation_rules:
        if rule.rule not in RULES:
            problems.append(f"unknown validation rule {rule.rule!r}")
    connected: dict[tuple[str, str], int] = {}
    for edge in spec.edges:
        source, target = nodes.get(edge.source), nodes.get(edge.target)
        label = f"edge {edge.source}->{edge.target}"
        if source is None or target is None:
            problems.append(f"{label}: missing node")
            continue
        producer, consumer = OPERATIONS.get(source.op), OPERATIONS.get(target.op)
        if producer is None or consumer is None:
            continue
        if producer.output is None or edge.source_port != "out":
            problems.append(f"{label}: {source.op} has no output port {edge.source_port!r}")
        if edge.target_port not in consumer.inputs:
            problems.append(f"{label}: {target.op} has no input port {edge.target_port!r}")
        key = (edge.target, edge.target_port)
        connected[key] = connected.get(key, 0) + 1
    for node in spec.nodes:
        for port in getattr(OPERATIONS.get(node.op), "inputs", ()):
            count = connected.get((node.id, port), 0)
            if count != 1:
                problems.append(
                    f"{node.id}: input {port!r} needs exactly one connection, has {count}"
                )
    if problems:
        raise PipelineValidationError(problems)
    return topological_order(spec)
