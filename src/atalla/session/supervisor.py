"""The session supervisor: a small CPU-only process that owns the two GPU workers and outlives notebook cells and browser connections.

It listens on a Unix socket inside a 0700 folder and accepts only the same user. Nothing is unloaded by a finished, failed or cancelled
request; objects and the model are freed only by ``release``, ``model_unload``, ``shutdown``, or by this process (and its sandbox) ending.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path

from .. import __version__
from . import assistant
from .memory import Budget
from .protocol import PROTOCOL, SessionError, receive, send

BOOT = "import sys,json,runpy; sys.path[:0]=json.loads(sys.argv[1]); m=sys.argv[2]; sys.argv=[m,sys.argv[3]]; runpy.run_module(m,run_name='__main__')"
SECRET = re.compile(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|_KEY$")
START_TIMEOUT_S = 900.0
OP_TIMEOUT_S = 600.0


class Child:
    """One worker process and the queues its answers are routed to."""

    def __init__(self, module: str, config: dict, paths: list[str], log: Path, env: dict):
        with log.open("ab") as handle:
            self.process = subprocess.Popen([sys.executable, "-u", "-c", BOOT, json.dumps(paths), module, json.dumps(config)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=handle, env=env, start_new_session=True)
        self.waiting: dict[str, queue.Queue] = {"ready": queue.Queue()}
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.ready = self._wait("ready", START_TIMEOUT_S, None)
        except SessionError as error:
            self.stop()
            raise SessionError("NOT_READY", f"{module.rsplit('.', 1)[-1]} did not start ({error.message}); see {log}") from None

    def _read(self) -> None:
        try:
            while (message := receive(self.process.stdout)) is not None:
                box = self.waiting.get(message.get("id"))
                if box is not None:
                    box.put(message)
        finally:
            for box in list(self.waiting.values()):
                box.put(None)

    def alive(self) -> bool:
        return self.process.poll() is None

    def _wait(self, identifier: str, timeout: float, on_event):
        box, deadline = self.waiting[identifier], time.monotonic() + timeout
        while True:
            try:
                message = box.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                raise SessionError("TIMEOUT", f"no answer within {timeout:g}s; the work may still be running") from None
            if message is None:
                raise SessionError("WORKER_LOST", "the worker process ended; its GPU objects are gone")
            if "event" in message:
                if on_event:
                    on_event(message["event"])
                continue
            self.waiting.pop(identifier, None)
            if not message.get("ok"):
                raise SessionError(message.get("code", "FAILED"), message.get("error", "the operation failed"))
            return message.get("result")

    def call(self, op: str, args: dict | None = None, timeout: float = OP_TIMEOUT_S, on_event=None):
        if not self.alive():
            raise SessionError("WORKER_LOST", "the worker process ended; its GPU objects are gone")
        identifier = uuid.uuid4().hex
        self.waiting[identifier] = queue.Queue()
        with self.lock:
            try:
                send(self.process.stdin, {"id": identifier, "op": op, "args": args or {}})
            except OSError:
                raise SessionError("WORKER_LOST", "the worker process ended; its GPU objects are gone") from None
        return self._wait(identifier, timeout, on_event)

    def stop(self) -> None:
        if self.alive():
            try:
                self.process.stdin.close()
                self.process.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)   # only the group this supervisor created: engine subprocesses included
        except OSError:
            pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def gpu_memory() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout.split("\n")[0]
        total, used, free, busy = [int(v) for v in out.split(",")]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return {"total_mib": total, "used_mib": used, "free_mib": free, "utilization_percent": busy}


def gpu_processes() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return [{"pid": int(a), "used_mib": int(b)} for a, b in (line.split(",") for line in out.splitlines() if line.strip())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


class Peak:
    """Samples device memory while an operation runs, so peaks are measured and not inferred from before/after."""

    def __init__(self, enabled: bool):
        self.enabled, self.peak, self.before, self.after = enabled, 0, None, None

    def __enter__(self):
        if not self.enabled:
            return self
        self.before = (gpu_memory() or {}).get("used_mib")
        self.peak, self._done = self.before or 0, threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        while not self._done.wait(0.2):
            self.peak = max(self.peak, (gpu_memory() or {}).get("used_mib", 0))

    def __exit__(self, *exc):
        if self.enabled:
            self._done.set()
            self._thread.join(timeout=5)
            self.after = (gpu_memory() or {}).get("used_mib")
            self.peak = max(self.peak, self.after or 0)


class Supervisor:
    def __init__(self, config: dict, memory=gpu_memory):
        self.config, self.memory = config, memory
        self.root = Path(config["root"])
        self.session_id = config.get("session_id") or f"ses-{uuid.uuid4().hex[:12]}"
        self.gpu = config["data_backend"] != "pandas"
        total = (memory() or {}).get("total_mib") if self.gpu else config.get("total_mib", 98304)
        if not total:
            raise SessionError("NOT_READY", "no NVIDIA GPU is visible")
        self.budget = Budget.plan(total, config["model_fraction"], config["data_gib"])
        self.data: Child | None = None
        self.model: Child | None = None
        self.generation, self.model_loads, self.reads_before = 0, 0, 0
        self.data_lock, self.model_lock, self.start_lock = threading.RLock(), threading.Lock(), threading.Lock()
        self.jobs: deque = deque(maxlen=200)
        self.done: OrderedDict[str, dict] = OrderedDict()
        self.expires_at = time.time() + config["ttl_s"] if config.get("ttl_s") else None
        self.state, self.stopping = "STARTING", threading.Event()

    # -- workers ----------------------------------------------------------------------------------------------------------------------
    def _env(self, data: bool) -> dict:
        env = {k: v for k, v in os.environ.items() if not SECRET.search(k)}
        if data and self.config["data_backend"] != "pandas":   # CPU tests keep their import path
            env.pop("LD_LIBRARY_PATH", None)   # the notebook's library path makes some RAPIDS imports hang (see rapids_worker)
            env.pop("PYTHONPATH", None)
        return env

    def start_data(self) -> dict:
        with self.start_lock:
            if self.data is not None and self.data.alive():
                return self.data.ready
            self.generation += 1
            source = str(Path(__file__).resolve().parents[2])
            paths = [p for p in [self.config.get("overlay"), *self.config.get("extras", [])] if p] + [source]
            config = {"backend": self.config["data_backend"], "generation": self.generation, "data_mib": self.budget.data_mib,
                      "roots": self.config["roots"]}
            self.data = Child("atalla.session.data_worker", config, paths, self.root / "data-worker.log", self._env(True))
            return self.data.ready

    def _data(self) -> Child:
        if self.data is None:
            raise SessionError("NOT_READY", "the data worker is not running")
        if not self.data.alive():
            self.start_data()   # a fresh worker has a new generation: every earlier handle is now stale
        return self.data

    def data_state(self) -> dict:
        return self._data().call("state", timeout=60)

    def data_call(self, method: str, params: dict) -> dict:
        if not self.data_lock.acquire(timeout=OP_TIMEOUT_S):
            raise SessionError("BUSY", "another data job is running")
        try:
            worker = self._data()
            for key in ("object", "left", "right"):
                value = params.get(key)
                if value is not None and not str(value).startswith(f"d{self.generation}-"):
                    raise SessionError("STALE_HANDLE", f"{value} belongs to an earlier data worker; load or restore it again")
            self._admit(worker, method, params)
            with Peak(self.gpu) as peak:
                started = time.perf_counter()
                result = worker.call("call", {"method": method, "params": params})
            self.jobs.append({"job": method, "seconds": round(time.perf_counter() - started, 3), "at": time.time(),
                              "gpu_before_mib": peak.before, "gpu_peak_mib": peak.peak or None, "gpu_after_mib": peak.after})
            return result
        finally:
            self.data_lock.release()

    def _admit(self, worker: Child, method: str, params: dict) -> None:
        if method in ("release", "checkpoint", "profile", "sample", "search", "predict", "estimate_load_mib"):
            return
        state = worker.call("state", timeout=60)
        sizes = {o["id"]: o["bytes"] // 2**20 + 1 for o in state["objects"]}
        if method == "load":
            estimate = worker.call("call", {"method": "estimate_load_mib", "params": {"path": params.get("path")}})["result"]
        elif method == "join":
            wanted = {k: params.get(k) for k in ("left", "right", "on")}
            estimate = worker.call("call", {"method": "estimate_join_mib", "params": wanted})["result"]
        elif method == "restore":
            estimate = 1
        else:
            estimate = 3 * sizes.get(params.get("object"), 0)
        free = (self.memory() or {}).get("free_mib") if self.gpu else self.budget.total_mib
        self.budget.admit_data(estimate, state["used_mib"], free or 0)

    def load_model(self, model_id: str, max_model_len: int = 4096, script: list | None = None) -> dict:
        with self.data_lock, self.start_lock:   # no data job may grow while vLLM measures free memory
            if self.model is not None and self.model.alive():
                return {**self.model.call("state", timeout=60), "already_loaded": True}
            if self.gpu:
                self.budget.admit_model((self.memory() or {}).get("free_mib", 0))
            config = {"backend": self.config["model_backend"], "model_id": model_id, "max_model_len": max_model_len,
                      "gpu_memory_utilization": self.config["model_fraction"], "script": script or []}
            paths = [str(Path(__file__).resolve().parents[2])]
            with Peak(self.gpu) as peak:
                started = time.perf_counter()
                self.model = Child("atalla.session.model_worker", config, paths, self.root / "model-worker.log", self._env(False))
            self.model_loads += 1
            self.jobs.append({"job": "model_load", "seconds": round(time.perf_counter() - started, 3), "at": time.time(),
                              "gpu_before_mib": peak.before, "gpu_peak_mib": peak.peak or None, "gpu_after_mib": peak.after})
            return self.model.call("state", timeout=60)

    def _model(self) -> Child:
        if self.model is None or not self.model.alive():
            raise SessionError("NOT_READY", "no model is loaded")
        return self.model

    def unload_model(self) -> dict:
        with self.start_lock:
            model, self.model = self.model, None
            if model is not None:
                model.stop()
            return {"unloaded": model is not None, "gpu": self.memory() if self.gpu else None}

    def generate(self, messages: list, max_tokens: int, temperature: float, request_id: str, on_text=None, wait: float = 0.0) -> dict:
        model = self._model()
        if not (self.model_lock.acquire(timeout=wait) if wait else self.model_lock.acquire(blocking=False)):
            raise SessionError("BUSY", "the model serves one generation at a time")
        try:
            return model.call("generate", {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "request_id": request_id},
                              on_event=(lambda e: on_text(e["text"])) if on_text else None, timeout=300)
        finally:
            self.model_lock.release()

    def structured(self, messages: list, schema: dict, max_tokens: int, request_id: str) -> dict:
        model = self._model()
        if not self.model_lock.acquire(blocking=False):
            raise SessionError("BUSY", "the model serves one generation at a time")
        try:
            return model.call("json", {"messages": messages, "schema": schema, "max_tokens": max_tokens, "request_id": request_id},
                              timeout=300)["value"]
        finally:
            self.model_lock.release()

    def cancel(self, request_id: str) -> dict:
        if self.model is None or not self.model.alive():
            return {"cancelled": False}
        return self.model.call("cancel", {"request_id": request_id}, timeout=30)

    # -- status -----------------------------------------------------------------------------------------------------------------------
    def status(self, _args: dict | None = None) -> dict:
        data, model = None, None
        busy = not self.data_lock.acquire(blocking=False)
        if not busy:
            self.data_lock.release()
        if self.data is not None and self.data.alive():
            data = {"pid": self.data.process.pid, "generation": self.generation, **{k: v for k, v in self.data.ready.items() if k == "versions"}}
            if not busy:
                state = self.data.call("state", timeout=60)
                data.update(objects=len(state["objects"]), used_mib=state["used_mib"], reads=state["reads"], backend=state["backend"])
        if self.model is not None and self.model.alive():
            model = self.model.call("state", timeout=60) if not self.model_lock.locked() else {"pid": self.model.process.pid, "generating": True}
        state = self.state
        if state == "READY":
            if self.expires_at and time.time() > self.expires_at:
                state = "EXPIRED"
            elif busy or self.model_lock.locked():
                state = "BUSY"
            elif data is None:
                state = "DEGRADED"
        return {"schema": PROTOCOL, "sdk": __version__, "session_id": self.session_id, "state": state, "expires_at": self.expires_at,
                "data": data, "model": model, "model_loads": self.model_loads, "budget": self.budget.as_dict(),
                "gpu": self.memory() if self.gpu else None, "gpu_processes": gpu_processes() if self.gpu else [],
                "jobs": list(self.jobs)[-20:]}

    # -- dispatch ---------------------------------------------------------------------------------------------------------------------
    def handle(self, op: str, args: dict, request_id: str, emit) -> object:
        if op == "status":
            return self.status()
        if op == "cancel":
            return self.cancel(str(args.get("request_id")))
        if op == "shutdown":
            return self.shutdown(args.get("checkpoint"))
        if self.expires_at and time.time() > self.expires_at:
            raise SessionError("EXPIRED", "the session time limit passed; checkpoint, shut down and start again")
        if op == "objects":
            return self.data_state()["objects"]
        if op == "data":
            method = args.get("method")
            if method not in ("load", "deduplicate", "filter", "join", "aggregate", "profile", "sample", "train_classifier", "predict",
                              "vector_index", "search", "release", "checkpoint", "restore"):
                raise SessionError("BAD_REQUEST", f"unknown data method {method!r}")
            if request_id in self.done:   # a retried request is answered, never executed twice
                return self.done[request_id]
            result = self.data_call(method, dict(args.get("params") or {}))
            self.done[request_id] = result
            while len(self.done) > 256:
                self.done.popitem(last=False)
            return result
        if op == "model_load":
            return self.load_model(args.get("model_id") or "Qwen/Qwen3.5-4B", int(args.get("max_model_len", 4096)), args.get("script"))
        if op == "model_unload":
            return self.unload_model()
        if op == "generate":
            return self.generate(args["messages"], int(args.get("max_tokens", 512)), float(args.get("temperature", 0.0)),
                                 args.get("request_id") or request_id, on_text=lambda t: emit({"type": "delta", "text": t}))
        if op == "ask":
            return assistant.ask(self, str(args.get("question", "")), args.get("datasets") or [], args.get("request_id") or request_id, emit)
        if op == "apply":
            return assistant.apply(self, args.get("calls") or [])
        if op == "propose":
            return assistant.propose(self, str(args.get("question", "")), args.get("datasets") or [], args.get("request_id") or request_id)
        raise SessionError("BAD_REQUEST", f"unknown operation {op!r}")

    def shutdown(self, checkpoint: str | None = None) -> dict:
        saved = self.data_call("checkpoint", {"folder": checkpoint}) if checkpoint else None
        self.state = "STOPPING"
        self.unload_model()
        with self.start_lock:
            data, self.data = self.data, None
            if data is not None:
                data.stop()
        self.state = "CLOSED"
        self.stopping.set()
        return {"state": "CLOSED", "checkpoint": saved and saved["result"], "gpu": self.memory() if self.gpu else None}

    # -- server -----------------------------------------------------------------------------------------------------------------------
    def serve(self) -> None:
        path = self.root / "supervisor.sock"
        path.unlink(missing_ok=True)
        self.start_data()   # before listening: a client never reaches a session without a data worker
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(32)
        server.settimeout(0.5)
        self.state = "READY"
        self._write_state()
        try:
            while not self.stopping.is_set():
                try:
                    connection, _ = server.accept()
                except TimeoutError:
                    continue
                threading.Thread(target=self._connection, args=(connection,), daemon=True).start()
            time.sleep(0.5)   # let the shutdown reply leave
        finally:
            server.close()
            path.unlink(missing_ok=True)
            self.state = "CLOSED"
            self._write_state()

    def _write_state(self, **extra) -> None:
        temporary = self.root / "state.tmp"
        temporary.write_text(json.dumps({"state": self.state, "session_id": self.session_id, "pid": os.getpid(), "sdk": __version__, **extra}))
        os.replace(temporary, self.root / "state.json")

    def _connection(self, connection: socket.socket) -> None:
        with connection:
            if hasattr(socket, "SO_PEERCRED"):
                _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
                if uid != os.getuid():
                    return
            stream = connection.makefile("rwb")
            connected = [True]

            def reply(message: dict) -> None:
                if connected[0]:
                    try:
                        send(stream, message)
                    except (OSError, ValueError):
                        connected[0] = False

            try:
                message = receive(stream)
                if message is None:
                    return
                if message.get("protocol") != PROTOCOL:
                    raise SessionError("VERSION_MISMATCH", f"this session speaks {PROTOCOL}")
                request_id = str(message.get("id"))

                def emit(event: dict) -> None:
                    reply({"event": event})

                reply({"ok": True, "result": self.handle(str(message.get("op")), dict(message.get("args") or {}), request_id, emit)})
            except SessionError as error:
                reply({"ok": False, "code": error.code, "error": error.message})
            except (KeyError, TypeError, ValueError) as error:
                reply({"ok": False, "code": "BAD_REQUEST", "error": f"{type(error).__name__}: {str(error)[:300]}"})
            except OSError:
                pass


def main(argv: list[str]) -> None:
    config = json.loads(argv[0])
    root = Path(config["root"])
    supervisor = Supervisor(config)
    signal.signal(signal.SIGTERM, lambda *_: supervisor.stopping.set())
    try:
        supervisor.serve()
    except BaseException as error:
        supervisor.state = "FAILED"
        supervisor._write_state(error=f"{type(error).__name__}: {str(error)[:500]}")
        raise
    finally:
        for child in (supervisor.model, supervisor.data):
            if child is not None:
                child.stop()
        shutil.rmtree(root / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
