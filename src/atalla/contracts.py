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
    d["ErrorResponse"] = _obj({"error": {"type": "string", "maxLength": 500}, "problems": {"type": "array", "items": {"type": "string"}},
                               "code": {"type": "string"}, "request_id": {"type": "string"}, "retryable": {"type": "boolean"}}, ["error"])   # code/request_id/retryable: ASGI backend only
    d["HealthReply"] = _obj({"status": {"const": "ok"}, "version": {"type": "string"}, "mode": {"type": "string"}, "protocol": {"type": "integer"}, "gpu_bridge": {"type": "boolean"}}, ["status", "version", "protocol"])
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
    d["WorkflowStartRequest"] = _obj({"workflow": ref("Workflow"), "key": {"type": "string", "minLength": 1, "maxLength": 120}, "confirmation": {"type": "string", "maxLength": 200},
                                      "track": {"enum": ["online"]}, "reuse": {"enum": ["new_version", "existing"]}}, ["workflow"])
    d["WorkflowPlanRequest"] = _obj({"workflow": ref("Workflow")}, ["workflow"])
    d["WorkflowPlan"] = _obj({"token": {"type": "string"}, "digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"}, "expires_at": {"type": "number"}, "workflow": {"type": "string"},
                              "session_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "model": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                              "objects": {"type": "array", "items": _obj({"id": {"type": "string"}, "name": {"type": "string"}, "version": {"type": "integer", "minimum": 1}}, ["id", "name", "version"])}},
                             ["token", "digest", "expires_at", "objects"])
    d["ExecutionCancelRequest"] = _obj({"id": {"type": "string", "minLength": 1}}, ["id"])
    d["ExecutionList"] = _obj({"executions": {"type": "array", "items": ref("ExecutionStatus")}}, ["executions"])
    d["AckRequest"] = _obj({"project": {"type": "string"}, "run": {"type": "string"}, "seq": {"type": "integer", "minimum": 0}}, ["project", "run", "seq"])
    d["ChatStatusEvent"] = _obj({**stream, "state": {"type": "string"}, "backend": {"type": ["string", "null"]},
                                   "served_model": {"type": ["object", "null"]}, "chat": _obj({"ready": {"type": "boolean"}, "reason": {"type": ["string", "null"]}}, ["ready"])}, ["schema", "seq", "state"])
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


# -- route table -> OpenAPI ---------------------------------------------------------------------------------------------------------------
# (method, path) -> (request definition, response definition, remote policy). Paths are the wire names the runtime serves under /api/. A route with no definition is
# listed as untyped (honest coverage; tests/test_runtime_openapi.py proves the table lists exactly the Runtime's handlers and the relay's allowlist).
# remote: "open" = allowed over the relay, "excluded" = never over the relay, "confirmed" = destructive shapes are refused over the relay (see cloud_worker.refused).
ROUTES: dict[tuple[str, str], tuple[str | None, str | None, str]] = {
    ("GET", "health"): (None, "HealthReply", "open"), ("GET", "capabilities"): (None, None, "open"), ("GET", "operations"): (None, None, "open"),
    ("GET", "datasets"): (None, None, "open"), ("GET", "datasets/preview"): (None, None, "open"), ("GET", "datasets/profile"): (None, None, "open"),
    ("POST", "datasets/upload"): (None, None, "open"), ("POST", "datasets/delete"): (None, None, "open"),
    ("GET", "quality"): (None, None, "open"), ("GET", "projects"): (None, None, "open"), ("POST", "projects"): (None, None, "open"),
    ("GET", "pipelines"): (None, None, "open"), ("GET", "pipelines/history"): (None, None, "open"), ("GET", "pipelines/revision"): (None, None, "open"),
    ("POST", "pipelines/save"): (None, None, "open"), ("POST", "pipelines/validate"): (None, None, "open"), ("POST", "pipelines/plan"): (None, None, "open"),
    ("POST", "pipelines/export-marimo"): (None, None, "open"), ("POST", "pipelines/run"): (None, None, "open"),
    ("GET", "runs"): (None, None, "open"), ("GET", "report"): (None, None, "open"), ("GET", "review"): (None, None, "open"), ("POST", "review/decide"): (None, None, "open"),
    ("GET", "sql/history"): (None, None, "open"), ("POST", "sql/query"): (None, None, "open"), ("POST", "sql/cancel"): (None, None, "open"),
    ("GET", "chat/status"): (None, None, "open"), ("POST", "chat/cancel"): (None, None, "open"), ("POST", "chat/approve"): (None, None, "open"),
    ("POST", "chat/stream"): (None, None, "open"),
    ("GET", "workspace/status"): (None, None, "open"), ("POST", "workspace/ask"): (None, None, "open"), ("POST", "workspace/propose"): (None, None, "open"),
    ("POST", "workspace/apply"): (None, None, "open"), ("POST", "workspace/cancel"): (None, None, "open"), ("POST", "workspace/load"): (None, None, "open"),
    ("POST", "workspace/data"): (None, None, "confirmed"), ("POST", "workspace/model"): (None, None, "confirmed"), ("POST", "workspace/shutdown"): (None, None, "confirmed"),
    ("GET", "gpu/status"): (None, None, "open"), ("GET", "gpu/provision"): (None, None, "open"), ("POST", "gpu/provision"): (None, None, "open"),
    ("POST", "gpu/jobs"): (None, None, "open"), ("GET", "gpu/jobs"): (None, None, "open"), ("POST", "gpu/jobs/cancel"): (None, None, "open"),
    ("POST", "gpu/model/load"): (None, None, "open"), ("POST", "gpu/model/unload"): (None, None, "confirmed"),
    ("POST", "session/rotate"): (None, None, "excluded"),
    ("GET", "tracking/runs"): (None, "RunList", "open"), ("GET", "tracking/events"): (None, "RunBatch", "open"), ("POST", "tracking/ack"): ("AckRequest", "AckReply", "open"),
    ("POST", "workflows/plan"): ("WorkflowPlanRequest", "WorkflowPlan", "open"), ("POST", "workflows/start"): ("WorkflowStartRequest", "ExecutionStatus", "open"),
    ("GET", "workflows/status"): (None, "ExecutionStatus", "open"), ("POST", "workflows/cancel"): ("ExecutionCancelRequest", "ExecutionStatus", "open"),
    ("GET", "workflows/list"): (None, "ExecutionList", "open"),
    ("GET", "download"): (None, None, "open"),
}


# Query parameters of the GET routes, read from the handlers (tests/test_contracts.py compares this table with the handler source, so a new query read cannot go undocumented).
# route -> {name: (JSON schema, required)}
_INT = {"type": "integer", "minimum": 0}
QUERY: dict[str, dict[str, tuple[dict, bool]]] = {
    "gpu/status": {"refresh": ({"type": "string", "enum": ["1"]}, False)},
    "gpu/jobs": {"id": ({"type": "string"}, True)},
    "datasets/preview": {"id": ({"type": "string"}, True), "offset": (_INT, False), "limit": ({"type": "integer", "minimum": 1, "maximum": 500, "default": 50}, False),
                         "column": ({"type": "string"}, False), "op": ({"type": "string"}, False), "value": ({"type": "string"}, False)},
    "datasets/profile": {"id": ({"type": "string"}, True)},
    "quality": {"id": ({"type": "string"}, True), "label": ({"type": "string"}, False), "text": ({"type": "string"}, False)},
    "tracking/events": {"project": ({"type": "string", "pattern": "^[A-Za-z0-9._-]{1,64}$"}, True), "run": ({"type": "string", "pattern": "^[A-Za-z0-9._-]{1,64}$"}, True),
                        "after": ({**_INT, "default": 0}, False), "limit": ({"type": "integer", "minimum": 1, "default": 200}, False)},
    "workflows/status": {"id": ({"type": "string"}, True)},
    "report": {"run": ({"type": "string"}, True)}, "review": {"run": ({"type": "string"}, True)},
    "pipelines/history": {"id": ({"type": "string"}, True)}, "pipelines/revision": {"id": ({"type": "string"}, True), "revision": ({"type": "integer", "minimum": 0}, True)},
    "download": {"path": ({"type": "string"}, True)},
}


def openapi() -> dict:
    """OpenAPI 3.1 for the runtime. Schemas are the contract definitions (one source); there is no handwritten second description of any typed route."""
    def swap(node):
        if isinstance(node, dict):
            return {k: (v.replace("#/definitions/", "#/components/schemas/") if k == "$ref" else swap(v)) for k, v in node.items()}
        return [swap(v) for v in node] if isinstance(node, list) else node

    schemas = swap(definitions())
    paths: dict = {}
    for (method, route), (request, response, remote) in sorted(ROUTES.items(), key=lambda i: (i[0][1], i[0][0])):
        ok = {"description": "OK", "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{response}"} if response else {"type": "object"}}}}
        if route == "chat/stream":
            ok = {"description": "text/event-stream of atalla.chat-event/1 frames: status, delta, proposal, error, done (exactly one terminal event)",
                  "content": {"text/event-stream": {"schema": {"type": "string"}}}}
        if route == "download":
            ok = {"description": "A file under runs/ or exports/", "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}
        operation = {"operationId": f"{method.lower()}_{route.replace('/', '_').replace('-', '_')}", "x-atalla-remote": remote,
                     "x-atalla-typed": bool(request or response), "security": [{"sessionToken": []}],
                     "responses": {"200": ok, **{str(c): {"description": t, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}}}
                                                for c, t in ((400, "Bad request"), (401, "Missing or invalid session token"), (403, "Refused"), (404, "No such endpoint"),
                                                             (409, "Conflict or confirmation needed"), (413, "Too large"), (422, "Invalid"), (429, "Rate limited"), (503, "Unavailable"))}}}
        if method == "GET" and route in QUERY:
            operation["parameters"] = [{"name": n, "in": "query", "required": req, "schema": sch} for n, (sch, req) in QUERY[route].items()]
        if method == "POST":
            operation["requestBody"] = {"required": True, "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{request}"} if request else {"type": "object"}}}}
        paths.setdefault(f"/api/{route}", {})[method.lower()] = operation
    return {"openapi": "3.1.0", "info": {"title": "Atalla runtime", "version": CONTRACTS, "description": "Loopback runtime served by the stdlib or ASGI backend; reachable from Studio only over the sealed relay."},
            "x-atalla-contract-digest": digest(), "servers": [{"url": "http://127.0.0.1:{port}", "variables": {"port": {"default": "0"}}}],
            "paths": paths, "components": {"schemas": schemas, "securitySchemes": {"sessionToken": {"type": "http", "scheme": "bearer"}}}}


def render_openapi() -> str:
    return json.dumps(openapi(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
