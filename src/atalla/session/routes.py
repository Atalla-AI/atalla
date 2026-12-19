"""What Studio may ask of a persistent session. Typed, allowlisted and bounded: no code, shell or host path crosses this boundary.

A dataset is named by its id in the runtime workspace, objects by their session handle. Generated cells are returned as text for the user to read
and run in their notebook; a remote caller can only ``apply`` the typed calls behind an answer.
"""

from __future__ import annotations

from .protocol import SessionError

HTTP = {"BAD_REQUEST": 400, "AUTH_REQUIRED": 401, "STALE_HANDLE": 409, "OUT_OF_BUDGET": 409, "BUSY": 429, "EXPIRED": 410, "NOT_READY": 503,
        "WORKER_LOST": 503, "TIMEOUT": 504, "CANCELLED": 409, "VERSION_MISMATCH": 400, "FAILED": 500}
DATA_METHODS = ("deduplicate", "filter", "aggregate", "profile", "sample", "search", "predict", "train_classifier", "vector_index", "release")


def _only(body: dict, *keys: str) -> dict:
    if set(body) - set(keys):
        raise SessionError("BAD_REQUEST", f"unknown field(s): {', '.join(sorted(set(body) - set(keys)))}")
    return body


def status(session) -> dict:
    state = session.status()
    state["objects"] = session._request("objects", {}, timeout=60) if state.get("data") and "objects" in state["data"] else None
    state.pop("gpu_processes", None)
    return {"configured": True, **state}


def act(session, runtime_workspace, route: str, body: dict) -> dict:
    if route == "ask":
        _only(body, "question", "datasets", "request_id")
        return session._request("ask", {"question": str(body.get("question", "")), "datasets": list(body.get("datasets") or []),
                                        "request_id": str(body.get("request_id") or "")} )
    if route == "propose":
        _only(body, "question", "datasets")
        return session._request("propose", {"question": str(body.get("question", "")), "datasets": list(body.get("datasets") or [])})
    if route == "apply":
        _only(body, "calls")
        return session.apply(list(body.get("calls") or []))
    if route == "cancel":
        _only(body, "request_id")
        request_id = str(body.get("request_id", ""))
        session.model.cancel(f"{request_id}-plan")
        return session.model.cancel(request_id)
    if route == "load":
        _only(body, "dataset_id")
        item = runtime_workspace.dataset(str(body.get("dataset_id", "")))
        return session._request("data", {"method": "load", "params": {"path": str(runtime_workspace.path(item["path"])), "name": item["id"]}})
    if route == "data":
        _only(body, "method", "params")
        method, params = body.get("method"), dict(body.get("params") or {})
        if method not in DATA_METHODS:
            raise SessionError("BAD_REQUEST", f"method must be one of {', '.join(DATA_METHODS)}")
        return session._request("data", {"method": method, "params": params})
    if route == "model":
        _only(body, "action")
        if body.get("action") not in ("load", "unload"):
            raise SessionError("BAD_REQUEST", "action must be load or unload")
        return session.model.load() if body["action"] == "load" else session.model.unload()
    if route == "shutdown":
        _only(body, "confirm")
        if body.get("confirm") != "SHUTDOWN":
            raise SessionError("BAD_REQUEST", 'send {"confirm": "SHUTDOWN"}; this unloads the model and every dataset')
        return session.shutdown()
    raise SessionError("BAD_REQUEST", "unknown workspace operation")
