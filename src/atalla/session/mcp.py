"""Model Context Protocol server (stdio) over a running GPU session.

    python -m atalla.session.mcp [--root /marimo/atalla-session]

Only the tools below exist. Nothing loads files, runs code, releases objects, unloads the model or shuts the session down. Tool results carry
data values (bounded aggregate rows and column statistics) to whichever client you connect, so connect only one you trust with them.
"""

from __future__ import annotations

import argparse
import json
import sys

from .. import __version__
from . import reference
from .client import DEFAULT_ROOT, GpuSession
from .protocol import SessionError

PROTOCOL_VERSION = "2025-06-18"
MAX_LINE = 100_000
_ID = {"type": "string", "description": "object id from list_objects"}


def _tool(name: str, description: str, required: list, **properties) -> dict:
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}}


TOOLS = [
    _tool("session_status", "State, memory budget and GPU use of the session.", []),
    _tool("list_objects", "Datasets and indexes resident on the GPU.", []),
    _tool("profile", "Column types, missing values and duplicate rows.", ["object"], object=_ID),
    _tool("aggregate", "Group and aggregate; returns at most 200 rows.", ["object", "metrics"], object=_ID,
          group_by={"type": "array"}, metrics={"type": "object"}, descending={"type": "boolean"}, limit={"type": "integer"}),
    _tool("filter", "Keep matching rows as a new object.", ["object", "column", "op"], object=_ID, column={"type": "string"},
          op={"type": "string"}, value={}),
    _tool("deduplicate", "Remove exact duplicate rows as a new object.", ["object"], object=_ID, subset={"type": "array"}),
    _tool("search_api", "Signatures and docs of the installed atalla.session API.", ["query"], query={"type": "string"}),
]
TYPES = {"string": str, "array": list, "object": dict, "boolean": bool, "integer": int}


def check(tool: dict, arguments) -> dict:
    schema = tool["inputSchema"]
    if not isinstance(arguments, dict):
        raise SessionError("BAD_REQUEST", "arguments must be an object")
    unknown = sorted(set(arguments) - set(schema["properties"]))
    missing = [k for k in schema["required"] if k not in arguments]
    if unknown or missing:
        raise SessionError("BAD_REQUEST", f"unknown arguments {unknown}, missing {missing}")
    for key, value in arguments.items():
        wanted = TYPES.get(schema["properties"][key].get("type"))
        if wanted and (not isinstance(value, wanted) or (wanted is int and isinstance(value, bool))):
            raise SessionError("BAD_REQUEST", f"{key} has the wrong type")
    return arguments


def call(session: GpuSession, name: str, arguments) -> dict:
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if tool is None:
        raise SessionError("BAD_REQUEST", f"unknown tool {str(name)[:80]!r}")
    args = dict(check(tool, arguments))
    if name == "search_api":
        return reference.search(args["query"])
    if name == "session_status":
        status = session.status()
        return {k: status.get(k) for k in ("state", "session_id", "sdk", "budget", "gpu", "model_loads")}
    if name == "list_objects":
        return {"objects": [{"id": o.id, "name": o.name, "kind": o.kind, "rows": o.rows_count, "columns": o.columns} for o in session.objects()]}
    target = args.pop("object")
    if name == "profile":
        return session.data.profile(target)
    made = getattr(session.data, name)(target, **args)
    return {"id": made.id, "rows": made.rows} if name == "aggregate" else {"id": made.id, "row_count": made.rows_count, "info": made.info}


def handle(session: GpuSession, message: dict) -> dict | None:
    """The JSON-RPC reply, or None for a notification."""
    identifier, method = message.get("id"), message.get("method")
    if identifier is None:
        return None
    reply = {"jsonrpc": "2.0", "id": identifier}
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method == "initialize":
        reply["result"] = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                           "serverInfo": {"name": "atalla-session", "version": __version__}}
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            body, failed = call(session, params.get("name"), params.get("arguments") or {}), False
        except SessionError as error:
            body, failed = {"code": error.code, "error": error.message}, True
        except Exception as error:   # one bad call must not end the server
            body, failed = {"code": "FAILED", "error": type(error).__name__}, True
        reply["result"] = {"content": [{"type": "text", "text": json.dumps(body, default=str)}], "isError": failed}
    else:
        reply["error"] = {"code": -32601, "message": "method not found"}
    return reply


def serve(session: GpuSession, source, sink) -> None:
    for line in source:
        try:
            if len(line) > MAX_LINE:
                raise ValueError("line too long")
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("not an object")
        except ValueError:
            answer = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            answer = handle(session, message)
        if answer is not None:
            sink.write(json.dumps(answer) + "\n")
            sink.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP server over a running Atalla GPU session")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    serve(GpuSession(parser.parse_args(argv).root), sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
