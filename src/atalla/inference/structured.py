"""Bounded parsing of model output into tool proposals. Output is untrusted data."""

import json
import uuid

from .protocol import ToolProposal
from .tools import TOOLS

MAX_BYTES = 4096


def parse_tool_call(text: str) -> ToolProposal:
    if len(text.encode()) > MAX_BYTES:
        raise ValueError("tool call too large")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {error.msg}") from None
    if not isinstance(data, dict) or set(data) != {"tool", "arguments"} or not isinstance(data["arguments"], dict):
        raise ValueError("expected exactly {tool, arguments}")
    spec = TOOLS.get(data["tool"])
    if spec is None:
        raise ValueError(f"unknown tool {data['tool']!r}")
    extra = set(data["arguments"]) - set(spec.arguments)
    if extra:
        raise ValueError(f"unexpected arguments: {sorted(extra)}")
    return ToolProposal(proposal_id=uuid.uuid4().hex, tool=spec.name, arguments=data["arguments"],
                        mutating=spec.mutating, requires_confirmation=True)
