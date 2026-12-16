"""Typed tool registry. Proposals are never executed here; execution needs a ToolApproval and
a workspace match. There is no Python, shell or arbitrary-SQL tool."""

import re
from dataclasses import dataclass

from ..exceptions import SecurityError
from .protocol import ToolApproval, ToolProposal


@dataclass(frozen=True)
class ToolSpec:
    name: str
    arguments: tuple[str, ...]
    mutating: bool


TOOLS = {
    "dataset_profile": ToolSpec("dataset_profile", ("dataset_id",), False),
    "sql_explain": ToolSpec("sql_explain", ("dataset_id", "query"), False),
    "quality_suggest": ToolSpec("quality_suggest", ("dataset_id",), False),
    "pipeline_draft_save": ToolSpec("pipeline_draft_save", ("pipeline_id", "spec"), True),
}


PIPELINE_ID = re.compile(r"[a-z0-9-]{1,48}")
MAX_ARGUMENT_CHARS = 500


def validate_arguments(spec: ToolSpec, arguments: dict, dataset_ids: list[str] | None = None) -> None:
    """Every argument of the tool present, each a bounded string; a dataset must be one the request was given access to."""
    if set(arguments) != set(spec.arguments):
        raise ValueError(f"{spec.name} takes exactly {list(spec.arguments)}")
    for name, value in arguments.items():
        if name == "spec" and isinstance(value, dict):   # a structured spec; the save endpoint validates its contents
            continue
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_ARGUMENT_CHARS:
            raise ValueError(f"argument {name!r} must be a string of 1 to {MAX_ARGUMENT_CHARS} characters")
    if "pipeline_id" in arguments and not PIPELINE_ID.fullmatch(arguments["pipeline_id"]):
        raise ValueError("pipeline_id has an unexpected form")
    if dataset_ids is not None and "dataset_id" in arguments and arguments["dataset_id"] not in dataset_ids:
        raise ValueError("the request has no access to that dataset")


def authorize(proposal: ToolProposal, approval: ToolApproval | None, workspace_id: str) -> ToolSpec:
    spec = TOOLS.get(proposal.tool)
    if spec is None:
        raise SecurityError(f"unknown tool {proposal.tool!r}")
    if approval is None or approval.proposal_id != proposal.proposal_id:
        # Read-only tools still require explicit confirmation in the UI: no invisible side effects.
        raise SecurityError("explicit user approval required")
    if not approval.approved:
        raise SecurityError("proposal was denied")
    if approval.workspace_id != workspace_id:
        raise SecurityError("workspace mismatch")
    return spec
