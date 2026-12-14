"""Typed tool registry. Proposals are never executed here; execution needs a ToolApproval and
a workspace match. There is no Python, shell or arbitrary-SQL tool."""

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
