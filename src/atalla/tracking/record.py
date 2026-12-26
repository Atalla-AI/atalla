"""Automatic, bounded operation records for the active online run. Never records parameters (they can hold filter values or paths): only the
method name, object references, timing and an error code."""

from __future__ import annotations


def _ref(value) -> dict | None:
    if isinstance(value, dict):
        return {k: value.get(k) for k in ("id", "name", "version", "kind", "rows") if value.get(k) is not None}
    return None


def operation(method: str, params: dict, answer: dict | None, seconds: float, error: BaseException | None) -> None:
    from .run import active_run

    run = active_run()
    if run is None:
        return
    try:
        inputs = [{"id": str(v)} for k, v in params.items() if k in ("object", "left", "right") and v is not None]
        outputs = []
        if isinstance(answer, dict):
            ref = _ref(answer.get("object"))
            if ref:
                outputs.append(ref)   # the object's own row count; any returned sample rows are never recorded
        data = {"method": method, "ok": error is None, "seconds": round(seconds, 4), "inputs": inputs, "outputs": outputs}
        if error is not None:
            data["error_code"] = type(error).__name__
        run._emit("operation", data)
    except Exception:   # tracking must never break a data operation
        return
