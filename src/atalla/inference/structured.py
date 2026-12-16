"""Bounded parsing of model output into tool proposals. Output is untrusted data."""

import json
import uuid

from .protocol import ToolProposal
from .tools import TOOLS, validate_arguments

MAX_BYTES = 4096


def parse_tool_call(text: str, dataset_ids: list[str] | None = None) -> ToolProposal:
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
    validate_arguments(spec, data["arguments"], dataset_ids)
    return ToolProposal(proposal_id=uuid.uuid4().hex, tool=spec.name, arguments=data["arguments"],
                        mutating=spec.mutating, requires_confirmation=True)


def proposal_instruction(dataset_ids: list[str]) -> str:
    return ("Decide whether one tool helps with the user's request. Reply with JSON {\"tool\": ..., \"arguments\": ...}. "
            "Use tool \"none\" when no tool is needed. Tools: dataset_profile (profile a dataset), sql_explain (explain a SQL query), "
            "quality_suggest (suggest data quality rules), pipeline_draft_save (save a pipeline draft), none. Dataset ids: " + ", ".join(dataset_ids))


def proposal_schema(dataset_ids: list[str]) -> dict:
    """JSON schema for exactly one registered tool (or none). Dataset ids are limited to the ones the request opted into."""
    fields = {"dataset_id": {"type": "string", "enum": list(dataset_ids)}, "query": {"type": "string", "maxLength": 500},
              "pipeline_id": {"type": "string", "pattern": "^[a-z0-9-]{1,48}$"}, "spec": {"type": "string", "maxLength": 500}}

    def option(name: str, arguments: tuple[str, ...]) -> dict:
        return {"type": "object", "additionalProperties": False, "required": ["tool", "arguments"],
                "properties": {"tool": {"const": name},
                               "arguments": {"type": "object", "additionalProperties": False, "required": list(arguments),
                                             "properties": {a: fields[a] for a in arguments}}}}

    return {"anyOf": [option(spec.name, spec.arguments) for spec in TOOLS.values()] + [option("none", ())]}


def parse_proposal(text: str, dataset_ids: list[str] | None = None) -> list[ToolProposal]:
    """Untrusted model text -> zero or one proposal. "none", malformed or unknown output gives no proposal."""
    try:
        return [parse_tool_call(text, dataset_ids)]
    except ValueError:
        return []
