"""The public session API.

    from atalla.session import GpuSession
    session = GpuSession.start(overlay="/marimo/atalla-rapids-26.12")   # idempotent: reconnects to a live session
    sales = session.data.load("/marimo/data/sales.parquet")
    clean = session.data.deduplicate(sales)
    session.model.load()
    session.assistant.ask("Which region earns the most?", datasets=[clean]).answer

Objects and the model stay on the GPU until ``session.data.release``, ``session.model.unload`` or ``session.shutdown``. Closing a notebook cell,
cancelling a reply or disconnecting unloads nothing.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import codegen
from .protocol import PROTOCOL, SessionError, receive, send

DEFAULT_ROOT = "/marimo/atalla-session"


@dataclass(frozen=True)
class ObjectRef:
    """A handle to an object held by the data worker. It stops working when that worker ends."""

    id: str
    name: str
    kind: str
    rows_count: int
    columns: dict
    bytes: int
    version: int = 1
    lineage: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)   # bounded result rows (aggregate only)

    @classmethod
    def of(cls, described: dict, rows: list | None = None) -> ObjectRef:
        return cls(described["id"], described["name"], described["kind"], described["rows"], described["columns"], described["bytes"],
                   described["version"], described["lineage"], described["info"], rows or [])

    def __repr__(self) -> str:
        return f"ObjectRef({self.id} {self.name!r} {self.kind}, {self.rows_count} rows)"


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    finish_reason: str
    calls: list
    results: list
    refused: list
    unverified_numbers: list
    code: str
    timing: dict
    provenance: str

    def __str__(self) -> str:
        return self.answer


def _id(value) -> str:
    return value.id if isinstance(value, ObjectRef) else str(value)


class DataApi:
    def __init__(self, session):
        self._session = session

    def _call(self, method: str, **params) -> dict:
        import time

        from ..tracking import record

        started = time.monotonic()
        try:
            answer = self._session._request("data", {"method": method, "params": {k: v for k, v in params.items() if v is not None}})
        except Exception as error:
            record.operation(method, params, None, time.monotonic() - started, error)
            raise
        record.operation(method, params, answer, time.monotonic() - started, None)
        return answer

    def _ref(self, method: str, **params) -> ObjectRef:
        answer = self._call(method, **params)
        return ObjectRef.of(answer["object"], answer.get("rows"))

    def load(self, path: str, name: str | None = None) -> ObjectRef:
        """Read .parquet, .csv or .jsonl from the session's data folders into GPU memory."""
        return self._ref("load", path=str(path), name=name)

    def deduplicate(self, object, subset: list | None = None, name: str | None = None) -> ObjectRef:
        return self._ref("deduplicate", object=_id(object), subset=subset, name=name)

    def filter(self, object, column: str, op: str, value=None, name: str | None = None) -> ObjectRef:
        return self._ref("filter", object=_id(object), column=column, op=op, value=value, name=name)

    def join(self, left, right, on: str, how: str = "inner", name: str | None = None) -> ObjectRef:
        return self._ref("join", left=_id(left), right=_id(right), on=on, how=how, name=name)

    def aggregate(self, object, group_by: list | None = None, metrics: dict | None = None, sort_by: str | None = None,
                  descending: bool = True, limit: int = 200, name: str | None = None) -> ObjectRef:
        return self._ref("aggregate", object=_id(object), group_by=group_by, metrics=metrics, sort_by=sort_by, descending=descending,
                         limit=limit, name=name)

    def train_classifier(self, object, text_column: str, label_column: str, test_fraction: float = 0.2, name: str | None = None) -> ObjectRef:
        return self._ref("train_classifier", object=_id(object), text_column=text_column, label_column=label_column,
                         test_fraction=test_fraction, name=name)

    def vector_index(self, object, text_column: str, name: str | None = None) -> ObjectRef:
        return self._ref("vector_index", object=_id(object), text_column=text_column, name=name)

    def profile(self, object) -> dict:
        return self._call("profile", object=_id(object))["result"]

    def sample(self, object, n: int = 5) -> dict:
        return self._call("sample", object=_id(object), n=n)["result"]

    def predict(self, object, texts: list) -> dict:
        return self._call("predict", object=_id(object), texts=texts)["result"]

    def search(self, object, query: str, top_k: int = 3) -> dict:
        return self._call("search", object=_id(object), query=query, top_k=top_k)["result"]

    def release(self, object) -> dict:
        """Free one object's GPU memory."""
        return self._call("release", object=_id(object))["result"]


class ModelApi:
    def __init__(self, session):
        self._session = session

    def load(self, model: str = "Qwen/Qwen3.5-4B", max_model_len: int = 4096) -> dict:
        """Load once; a second call returns the running model."""
        return self._session._request("model_load", {"model_id": model, "max_model_len": max_model_len}, timeout=1200)

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0, request_id: str | None = None, on_text=None) -> dict:
        return self._session._request("generate", {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                                                   "temperature": temperature, "request_id": request_id or uuid.uuid4().hex}, on_event=on_text
                                      and (lambda event: on_text(event["text"])))

    def cancel(self, request_id: str) -> dict:
        """Stop one generation. The model and every object stay loaded."""
        return self._session._request("cancel", {"request_id": request_id}, timeout=30)

    def unload(self) -> dict:
        return self._session._request("model_unload", {}, timeout=120)


class AssistantApi:
    def __init__(self, session):
        self._session = session

    def ask(self, question: str, datasets: list | None = None, on_event=None, request_id: str | None = None) -> Answer:
        result = self._session._request("ask", {"question": question, "datasets": [_id(d) for d in datasets or []],
                                                "request_id": request_id or uuid.uuid4().hex}, on_event=on_event)
        return Answer(**result)

    def propose_cell(self, request: str, datasets: list | None = None) -> dict:
        """A cell written by the model and checked against this SDK. Read it before running it."""
        return self._session._request("propose", {"question": request, "datasets": [_id(d) for d in datasets or []],
                                                  "request_id": uuid.uuid4().hex})

    def run_cell(self, code: str, approved: bool = False) -> dict:
        """Run a generated cell in THIS process after you have read it (``approved=True``)."""
        if not approved:
            raise SessionError("AUTH_REQUIRED", "read the cell, then call run_cell(code, approved=True)")
        return codegen.execute(code, self._session, api_surface(self._session))


class GpuSession:
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.data, self.model, self.assistant = DataApi(self), ModelApi(self), AssistantApi(self)

    # -- transport --------------------------------------------------------------------------------------------------------------------
    def _request(self, op: str, args: dict, on_event=None, timeout: float = 900.0, request_id: str | None = None):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(timeout)
        try:
            try:
                connection.connect(str(self.root / "supervisor.sock"))
            except OSError:
                raise SessionError("NOT_READY", "no session is running here; call GpuSession.start()") from None
            stream = connection.makefile("rwb")
            send(stream, {"protocol": PROTOCOL, "id": request_id or uuid.uuid4().hex, "op": op, "args": args})
            while (message := receive(stream)) is not None:
                if "event" in message:
                    if on_event:
                        on_event(message["event"])
                    continue
                if not message.get("ok"):
                    raise SessionError(message.get("code", "FAILED"), message.get("error", "failed"))
                return message.get("result")
            raise SessionError("WORKER_LOST", "the supervisor closed the connection")
        except TimeoutError:
            raise SessionError("TIMEOUT", f"no answer within {timeout:g}s") from None
        except OSError:
            raise SessionError("WORKER_LOST", "the connection to the supervisor broke") from None
        finally:
            connection.close()

    # -- lifecycle --------------------------------------------------------------------------------------------------------------------
    def alive(self) -> bool:
        try:
            self._request("status", {}, timeout=60)
        except SessionError:
            return False
        return True

    @classmethod
    def attach(cls, root: str | Path = DEFAULT_ROOT) -> GpuSession:
        session = cls(root)
        session._request("status", {}, timeout=60)
        return session

    @classmethod
    def start(cls, root: str | Path = DEFAULT_ROOT, overlay: str | None = None, extras: list | None = None, data_folders: list | None = None,
              model_fraction: float = 0.45, data_gib: float = 35.0, ttl_s: float | None = None, data_backend: str = "rapids",
              model_backend: str = "vllm", wait_s: float = 600.0) -> GpuSession:
        """Start the detached supervisor and data worker, or return the session already running in ``root``."""
        session = cls(root)
        if session.alive():
            return session
        root = Path(root)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        if data_backend == "rapids" and overlay is None:
            from ..runtime import molab_setup

            ready = molab_setup.status()
            if ready["state"] != "READY":
                raise SessionError("NOT_READY", f"the RAPIDS environment is {ready['state']}; run atalla.runtime.molab_setup.start() first")
            overlay, extras = ready["overlay"], extras if extras is not None else ready.get("extras")
        config = {"root": str(root), "overlay": overlay, "extras": list(extras or []), "roots": [str(root), *map(str, data_folders or [])],
                  "model_fraction": model_fraction, "data_gib": data_gib, "ttl_s": ttl_s, "data_backend": data_backend,
                  "model_backend": model_backend}
        import atalla

        source = str(Path(atalla.__file__).resolve().parents[1])
        boot = "import sys,json; sys.path.insert(0, sys.argv[1]); from atalla.session.supervisor import main; main([sys.argv[2]])"
        (root / "state.json").unlink(missing_ok=True)
        with (root / "supervisor.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-u", "-c", boot, source, json.dumps(config)], stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=log, start_new_session=True)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if (root / "supervisor.sock").exists() and session.alive():
                return session
            if process.poll() is not None:
                break
            time.sleep(0.5)
        detail = ""
        try:
            detail = json.loads((root / "state.json").read_text()).get("error", "")
        except (OSError, ValueError):
            pass
        raise SessionError("NOT_READY", f"the session did not start {detail}; see {root / 'supervisor.log'}")

    def status(self) -> dict:
        return self._request("status", {}, timeout=120)

    def objects(self) -> list[ObjectRef]:
        return [ObjectRef.of(o) for o in self._request("objects", {}, timeout=120)]

    def object(self, identifier: str) -> ObjectRef:
        for item in self.objects():
            if item.id == identifier:
                return item
        raise SessionError("STALE_HANDLE", f"no live object {identifier!r}")

    def apply(self, calls: list) -> dict:
        """Run calls from an earlier answer and keep the derived objects."""
        return self._request("apply", {"calls": calls})

    def checkpoint(self, folder: str | None = None) -> dict:
        return self._request("data", {"method": "checkpoint", "params": {"folder": folder or str(self.root / "checkpoint")}})["result"]

    def restore(self, folder: str | None = None) -> dict:
        return self._request("data", {"method": "restore", "params": {"folder": folder or str(self.root / "checkpoint")}})["result"]

    def shutdown(self, checkpoint: str | None = None) -> dict:
        """Unload the model, end both workers and free the GPU. ``checkpoint`` saves the datasets first."""
        result = self._request("shutdown", {"checkpoint": checkpoint}, timeout=300)
        deadline = time.monotonic() + 30
        while (self.root / "supervisor.sock").exists() and time.monotonic() < deadline:
            time.sleep(0.1)   # the workers are already gone; wait for the supervisor to leave as well
        return result


def api_surface(session) -> dict:
    """Dotted name -> real method, for checking generated cells against what is installed."""
    session = session or GpuSession("/nonexistent")
    surface = {f"session.data.{n}": getattr(session.data, n) for n in dir(session.data) if not n.startswith("_")}
    surface.update({f"session.model.{n}": getattr(session.model, n) for n in ("generate",)})
    surface.update({"session.assistant.ask": session.assistant.ask, "session.status": session.status, "session.objects": session.objects,
                    "session.object": session.object})
    return surface
