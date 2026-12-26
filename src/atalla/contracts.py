"""Cross-runtime contracts: the one place the wire shapes shared with Atalla Studio are defined.

``schemas/contracts.json`` is generated from :func:`document` (``python scripts/generate_contracts.py``; CI runs ``--check``).
Studio generates its zod validators and TypeScript types from that file and fails its own CI when they drift.
Operation definitions are NOT duplicated here: they come from ``schemas/operations.json``, which is exported from ``core.registry`` (the registry is the
source of truth) and referenced as ``Operation`` below.
"""

from __future__ import annotations

import hashlib
import json

CONTRACTS = "atalla.contracts/1"
ID64 = {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"}
SHA = {"type": "string", "pattern": r"^[0-9a-f]{64}$"}
TS = {"type": "string", "maxLength": 40}
# an integer a JavaScript number cannot hold exactly travels as {"$int64": "<decimal>"} (atalla.projection/2); plain numbers are safe integers or floats
INT64 = {"$ref": "#/definitions/WireInt"}
NUM_OR_INT64 = {"anyOf": [{"type": "number"}, INT64]}


def _obj(props: dict, required: list[str] | None = None, additional: bool = True) -> dict:
    out = {"type": "object", "properties": props, "required": sorted(required if required is not None else props), "additionalProperties": additional}
    return out


def definitions() -> dict[str, dict]:
    ref = lambda name: {"$ref": f"#/definitions/{name}"}   # noqa: E731
    d: dict[str, dict] = {}
    d["WireInt"] = {"type": "object", "properties": {"$int64": {"type": "string", "pattern": r"^-?[0-9]+$"}}, "required": ["$int64"], "additionalProperties": False}
    d["ErrorResponse"] = _obj({"error": {"type": "string", "maxLength": 500}, "problems": {"type": "array", "items": {"type": "string"}}}, ["error"])
    d["ObjectRef"] = _obj({
        "id": {"type": "string", "minLength": 1}, "name": {"type": "string", "minLength": 1}, "kind": {"enum": ["frame", "classifier", "index"]},
        "rows": {"type": "integer", "minimum": 0}, "bytes": {"type": "integer", "minimum": 0}, "version": {"type": "integer", "minimum": 1},
        "columns": {"type": "object", "additionalProperties": {"type": "string"}}, "info": {"type": "object"},
        "lineage": {"type": "array", "items": _obj({"op": {"type": "string"}, "parents": {"type": "array", "items": {"type": "string"}}})}})
    d["ObjectRefLite"] = _obj({"id": {"type": "string", "minLength": 1}, "name": {"type": "string", "minLength": 1}, "version": {"type": "integer", "minimum": 1},
                               "kind": {"enum": ["frame", "classifier", "index"]}, "rows": {"type": "integer", "minimum": 0}, "bytes": {"type": "integer", "minimum": 0}},
                              ["id", "name", "version", "kind"])
    d["Capabilities"] = _obj({"sdk": {"type": "string"}, "protocol": {"type": "array", "items": {"type": "string"}}, "methods": {"type": "array", "items": {"type": "string"}},
                              "model": {"type": ["object", "null"]}, "sync_modes": {"type": "array", "items": {"enum": ["local", "browser_mirror"]}}}, ["sdk"])
    d["WorkflowNode"] = _obj({"id": {"type": "string", "pattern": r"^[a-z][a-z0-9_]{0,40}$"}, "op": {"type": "string", "minLength": 1, "maxLength": 40},
                              "params": {"type": "object"}, "position": _obj({"x": {"type": "number"}, "y": {"type": "number"}})})
    d["WorkflowEdge"] = _obj({"source": {"type": "string"}, "target": {"type": "string"}, "source_port": {"type": "string", "default": "out"},
                              "target_port": {"type": "string", "default": "in"}, "label": {"type": "string", "maxLength": 60}}, ["source", "target"])
    d["Workflow"] = _obj({
        "schema": {"const": "atalla.studio-workflow/1"}, "id": {"type": "string", "pattern": r"^[a-z][a-z0-9-]{2,60}$"},
        "title": {"type": "string", "minLength": 3, "maxLength": 80}, "summary": {"type": "string", "minLength": 10, "maxLength": 300},
        "category": {"enum": ["analyze", "persist", "release"], "default": "analyze"},
        "pattern": _obj({"xyflow": {"type": "string", "maxLength": 80}, "idea": {"type": "string", "maxLength": 200}}),
        "requires": {"type": "array", "items": _obj({"object": {"type": "string", "minLength": 1}, "columns": {"type": "array", "items": {"type": "string"}, "default": []}}, ["object"])},
        "nodes": {"type": "array", "items": ref("WorkflowNode"), "minItems": 2, "maxItems": 24},
        "edges": {"type": "array", "items": ref("WorkflowEdge"), "minItems": 1, "maxItems": 40}},
        ["schema", "id", "title", "summary", "pattern", "requires", "nodes", "edges"])
    d["ExecutionStep"] = _obj({"node": {"type": "string"}, "op": {"type": "string"}, "state": {"enum": ["pending", "running", "done", "failed", "skipped", "cancelled"]},
                               "seconds": {"type": "number", "minimum": 0}, "detail": {"type": "string", "maxLength": 500}, "outputs": {"type": "array", "items": ref("ObjectRefLite")}},
                              ["node", "op", "state"])
    d["ExecutionStatus"] = _obj({"schema": {"const": "atalla.execution/1"}, "execution_id": ID64, "run_id": ID64, "workflow_id": {"type": "string"},
                                 "state": {"enum": ["queued", "running", "succeeded", "failed", "cancelled"]}, "steps": {"type": "array", "items": ref("ExecutionStep")},
                                 "error": {"type": ["string", "null"]}, "objects": {"type": "array", "items": ref("ObjectRefLite")},
                                 "narration": {"anyOf": [{"type": "object"}, {"type": "null"}]}, "evidence_items": {"type": "integer", "minimum": 0}},
                                ["schema", "execution_id", "run_id", "workflow_id", "state", "steps"])
    d["RunSummary"] = _obj({
        "run_id": ID64, "project": ID64, "name": {"type": "string", "maxLength": 200}, "status": {"enum": ["RUNNING", "FINISHED", "FAILED", "INTERRUPTED"]},
        "created": TS, "finished": {"anyOf": [TS, {"type": "null"}]}, "sdk": {"anyOf": [{"type": "string", "maxLength": 40}, {"type": "null"}]},
        "tags": {"type": "array", "items": {"type": "string"}}, "config_keys": {"type": "array", "items": {"type": "string"}},
        "events": {"type": "integer", "minimum": 0}, "journal_ok": {"type": "boolean"}, "sync_mode": {"type": "string"},
        "sync_state": {"enum": ["LOCAL_ONLY", "PENDING", "SYNCING", "SYNCED", "RETRYING", "CONFLICT", "REJECTED"]}, "acked_seq": {"type": "integer", "minimum": 0}},
        ["run_id", "project", "name", "status", "created", "events", "journal_ok", "sync_mode", "sync_state", "acked_seq"])
    d["RunList"] = _obj({"schema": {"const": "atalla.run-list/1"}, "runs": {"type": "array", "items": ref("RunSummary")}, "truncated": {"type": "boolean", "default": False}}, ["schema", "runs"])
    d["RunEvent"] = _obj({
        "seq": {"type": "integer", "minimum": 1}, "event_id": {"type": "string", "minLength": 1, "maxLength": 64}, "kind": {"type": "string", "minLength": 1, "maxLength": 24},
        "step": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "ts": TS, "mono": {"anyOf": [{"type": "number"}, {"type": "null"}]}, "sha256": SHA,
        "projection": {"const": "atalla.projection/2"}, "data": {"anyOf": [{"type": "object"}, {"type": "null"}]}}, ["seq", "event_id", "kind", "ts", "sha256", "projection", "data"])
    d["RunBatch"] = _obj({
        "schema": {"const": "atalla.run-events/1"}, "run_id": {"type": "string"}, "project": {"type": "string"}, "after": {"type": "integer", "minimum": 0},
        "events": {"type": "array", "items": ref("RunEvent"), "maxItems": 200}, "next": {"type": "integer", "minimum": 0}, "last_seq": {"type": "integer", "minimum": 0},
        "more": {"type": "boolean"}, "status": {"enum": ["RUNNING", "FINISHED", "FAILED", "INTERRUPTED"]}, "journal_ok": {"type": "boolean"},
        "journal_problem": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "acked_seq": {"type": "integer", "minimum": 0, "default": 0}},
        ["schema", "run_id", "project", "after", "events", "next", "last_seq", "more", "status", "journal_ok"])
    d["AckReply"] = _obj({"run_id": {"type": "string"}, "acked_seq": {"type": "integer", "minimum": 0}, "last_seq": {"type": "integer", "minimum": 0}, "sync_state": {"type": "string"}, "sync_mode": {"type": "string"}},
                         ["run_id", "acked_seq", "last_seq"])
    # SSE: the event NAME is on the `event:` line; the data line is one of these payloads (see inference/transport.py `frame`).
    stream = {"schema": {"const": "atalla.chat-event/1"}, "seq": {"type": "integer", "minimum": 0}, "request_id": {"type": "string"}, "provenance": {"type": "string"}}
    d["ChatStatusEvent"] = _obj({**stream, "state": {"type": "string"}, "backend": {"type": "string"}}, ["schema", "seq", "state"])
    d["ChatDeltaEvent"] = _obj({**stream, "index": {"type": "integer", "minimum": 0}, "text": {"type": "string"}}, ["schema", "seq", "text"])
    d["ChatProposalEvent"] = _obj({**stream, "proposal": {"type": "object"}}, ["schema", "seq", "proposal"])
    d["ChatErrorEvent"] = _obj({**stream, "code": {"type": "string"}, "message": {"type": "string", "maxLength": 300}}, ["schema", "seq", "message"])
    d["ChatDoneEvent"] = _obj({**stream, "finish": {"type": "string"}, "tokens": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "chunks": {"type": "integer", "minimum": 0}}, ["schema", "seq"])
    return d


def document() -> dict:
    return {"$schema": "http://json-schema.org/draft-07/schema#", "schema": CONTRACTS, "definitions": definitions(),
            "projection": {"version": "atalla.projection/2", "int64_key": "$int64", "safe_integer": 2**53 - 1}}


def render() -> str:
    return json.dumps(document(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def digest() -> str:
    return hashlib.sha256(render().encode()).hexdigest()
