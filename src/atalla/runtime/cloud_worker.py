"""molab cloud mode: a worker on the GPU notebook host that serves Studio with no computer of the user's in between.

Topology: Studio (browser) <-> Firebase Realtime Database (relay, ciphertext only) <-> this worker (outbound HTTPS only) -> the Atalla runtime
on the worker's own loopback -> the same allowlisted molab agent used in Pair mode -> the GPU. Nothing listens on a public port.

Security model:
  * the signed-in Studio user creates a session ``relay/<uid>/<sid>`` with an expiry and shows a one-time connect code;
  * the code carries a random 256-bit key that is NEVER written to the database; every request and answer is AES-256-GCM sealed with it, bound to
    the user, session, direction, request id and sequence number, so the database operator can neither read nor forge them;
  * only the signed-in owner may create requests (database rules); the worker holds no Firebase, Google, Pair or Hugging Face credential;
  * only the runtime's own typed routes are served; there is no shell, code or path operation;
  * deleting the session in Studio (or its expiry) stops the worker.

The connect code is a secret: paste it into the password field of the notebook, never into a cell.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

SCHEMA = "atalla.relay/1"
ROOT = "/marimo/atalla-cloud"
CODE_PREFIX = "atalla1."
ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
SID = re.compile(r"^[A-Za-z0-9_-]{32,64}$")
ROUTE = re.compile(r"^([a-z0-9_-]+(?:/[a-z0-9_-]+){0,3})(\?[A-Za-z0-9_.=&%+-]{0,400})?$")
DATABASE_HOSTS = (".firebaseio.com", ".firebasedatabase.app")
MAX_REQUEST_AGE_S = 300
MAX_RESPONSE = 4_000_000
FRAME = 200_000
POLL_ACTIVE_S, POLL_IDLE_S, BEAT_S = 0.4, 2.0, 10.0
EXCLUDED = {"session/rotate"}


class CloudError(Exception):
    """Messages never contain the connect code, the key or a session path."""


@dataclass(frozen=True)
class Connect:
    database: str
    uid: str
    sid: str
    key: bytes

    def __repr__(self) -> str:   # never print the key
        return "Connect(<redacted>)"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _database(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme == "https" and host.endswith(DATABASE_HOSTS) and not parts.username and parts.path in ("", "/"):
        return url.rstrip("/")
    if os.environ.get("ATALLA_RELAY_EMULATOR") == "1" and parts.scheme == "http" and host in ("127.0.0.1", "localhost"):
        return url.rstrip("/")
    raise CloudError("the connect code does not name a Firebase Realtime Database")


def parse_code(code: str) -> Connect:
    code = (code or "").strip()
    if not code.startswith(CODE_PREFIX) or len(code) > 1000:
        raise CloudError("this is not an Atalla connect code; copy it again from Studio")
    try:
        data = json.loads(_unb64(code[len(CODE_PREFIX):]))
        uid, sid, key, database = str(data["u"]), str(data["s"]), _unb64(str(data["k"])), str(data["d"])
    except (ValueError, KeyError, TypeError):
        raise CloudError("the connect code is damaged; copy it again from Studio") from None
    if not ID.match(uid) or not SID.match(sid) or len(key) != 32:
        raise CloudError("the connect code is damaged; copy it again from Studio")
    return Connect(_database(database), uid, sid, key)


class Seal:
    """AES-256-GCM with a key derived from the connect key; the associated data pins every message to its place."""

    def __init__(self, connect: Connect):
        try:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        except ImportError:
            raise CloudError("the `cryptography` package is missing on this host: python3.13 -m pip install cryptography") from None
        derived = HKDF(algorithm=hashes.SHA256(), length=32, salt=SCHEMA.encode(), info=f"{connect.uid}/{connect.sid}".encode()).derive(connect.key)
        self._aead, self._prefix = AESGCM(derived), f"{SCHEMA}|{connect.uid}|{connect.sid}"

    def _aad(self, kind: str, rid: str, seq: int) -> bytes:
        return f"{self._prefix}|{kind}|{rid}|{seq}".encode()

    def seal(self, value: dict, kind: str, rid: str, seq: int = 0) -> dict:
        iv = os.urandom(12)
        return {"iv": _b64(iv), "ct": _b64(self._aead.encrypt(iv, json.dumps(value, separators=(",", ":")).encode(), self._aad(kind, rid, seq)))}

    def open(self, message: dict, kind: str, rid: str, seq: int = 0) -> dict:
        try:
            value = json.loads(self._aead.decrypt(_unb64(message["iv"]), _unb64(message["ct"]), self._aad(kind, rid, seq)))
        except Exception:   # wrong key, altered, moved or malformed
            raise CloudError("a message could not be authenticated") from None
        if not isinstance(value, dict):
            raise CloudError("a message has the wrong shape")
        return value


class Relay:
    """The few Realtime Database REST calls used, on one persistent connection per thread."""

    def __init__(self, connect: Connect):
        parts = urlsplit(connect.database)
        self._parts, self._local = parts, threading.local()
        # only the emulator (plain http) needs the namespace spelled out
        self._namespace = "" if parts.scheme == "https" else "?ns=" + os.environ.get("ATALLA_RELAY_NAMESPACE", "demo-atalla")
        self.base = f"/relay/{quote(connect.uid)}/{quote(connect.sid)}"

    def _connection(self) -> http.client.HTTPConnection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            kind = http.client.HTTPSConnection if self._parts.scheme == "https" else http.client.HTTPConnection
            connection = self._local.connection = kind(self._parts.hostname, self._parts.port, timeout=30)
        return connection

    def call(self, method: str, path: str, value=None):
        body = None if value is None else json.dumps(value, separators=(",", ":"))
        for attempt in (1, 2):
            connection = self._connection()
            try:
                connection.request(method, f"{self.base}/{path}.json{self._namespace}", body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                data = response.read()
                break
            except (OSError, http.client.HTTPException):
                connection.close()
                self._local.connection = None
                if attempt == 2:
                    raise CloudError("the relay did not answer") from None
        if response.status in (401, 403):
            raise PermissionError("the session is closed or expired")
        if response.status != 200:
            raise CloudError(f"the relay answered HTTP {response.status}")
        return json.loads(data or b"null")


def allowed(method: str, path: str) -> bool:
    """Only the typed routes the Atalla runtime implements."""
    from .api import Runtime

    match = ROUTE.match(path)
    if method not in ("GET", "POST") or not match or match.group(1) in EXCLUDED:
        return False
    route = match.group(1)
    if (method, route) in (("POST", "chat/stream"), ("GET", "download")):
        return True
    name = route.replace("/", "_").replace("-", "_")
    return name.isidentifier() and hasattr(Runtime, f"{method.lower()}_{name}")


class Worker:
    def __init__(self, relay, seal: Seal, port: int, token: str, clock=time.time):
        self.relay, self.seal, self.port, self.token, self.clock = relay, seal, port, token, clock
        self.seen: set[str] = set()
        self.active: dict[str, http.client.HTTPConnection] = {}
        self.aborted: set[str] = set()
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(8)

    # -- one request ------------------------------------------------------------------------------------------------------------------
    def accept(self, rid: str, message) -> threading.Thread | None:
        """Authenticate, check freshness and replay, then serve on a thread. Anything unauthenticated is dropped without an answer."""
        if not ID.match(rid) or rid in self.seen or not isinstance(message, dict):
            return None
        try:
            request = self.seal.open(message, "req", rid)
        except CloudError:
            return None
        if abs(self.clock() - float(request.get("issuedAt", 0)) / 1000) > MAX_REQUEST_AGE_S:
            return None
        self.seen.add(rid)
        if "abort" in request:
            self.abort(str(request["abort"]))
            return None
        thread = threading.Thread(target=self._serve, args=(rid, request), daemon=True)
        thread.start()
        return thread

    def abort(self, rid: str) -> None:
        """The browser stopped listening: closing the upstream connection makes the runtime cancel generation."""
        with self._lock:
            self.aborted.add(rid)
            connection = self.active.get(rid)
        if connection is not None and connection.sock is not None:
            try:
                connection.sock.shutdown(2)
            except OSError:
                pass

    def _emit(self, rid: str, seq: int, status: int, kind: str, data: bytes, done: bool) -> None:
        frame = {"status": status, "type": kind, "data": _b64(data), "done": done}
        self.relay.call("PUT", f"res/{rid}/{seq:06d}", self.seal.seal(frame, "res", rid, seq))

    def _error(self, rid: str, status: int, message: str, seq: int = 0) -> None:
        self._emit(rid, seq, status, "application/json", json.dumps({"error": message, "problems": [message]}).encode(), True)

    def _serve(self, rid: str, request: dict) -> None:
        with self._slots:
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=330)
            with self._lock:
                self.active[rid] = connection
            seq = 0
            try:
                method, path = str(request.get("method")), str(request.get("path"))
                if not allowed(method, path):
                    return self._error(rid, 404, "this operation is not available in cloud mode")
                body = request.get("body")
                headers = {"Authorization": f"Bearer {self.token}"}
                if method == "POST":
                    headers["Content-Type"] = "application/json"
                connection.request(method, f"/api/{path}", body.encode() if isinstance(body, str) else None, headers)
                response = connection.getresponse()
                kind = response.getheader("Content-Type") or "application/octet-stream"
                if kind.startswith("text/event-stream"):
                    while rid not in self.aborted:
                        chunk = response.read1(FRAME)
                        self._emit(rid, seq, response.status, kind, chunk, not chunk)
                        seq += 1
                        if not chunk:
                            break
                        time.sleep(0.3)   # coalesce tokens: fewer database writes
                    return None
                data = response.read(MAX_RESPONSE + 1)
                if len(data) > MAX_RESPONSE:
                    return self._error(rid, 413, "the answer is too large for cloud mode")
                for start in range(0, max(len(data), 1), FRAME):
                    self._emit(rid, seq, response.status, kind, data[start:start + FRAME], start + FRAME >= len(data))
                    seq += 1
            except PermissionError:
                pass   # the session ended while answering
            except (OSError, http.client.HTTPException, CloudError):
                if rid not in self.aborted:
                    try:
                        self._error(rid, 502, "the worker could not complete the request", seq)
                    except (OSError, CloudError):
                        pass
            finally:
                connection.close()
                with self._lock:
                    self.active.pop(rid, None)
            return None

    # -- the loop ---------------------------------------------------------------------------------------------------------------------
    def session_open(self) -> bool:
        meta = self.relay.call("GET", "meta")
        return bool(meta) and float(meta.get("expiresAt", 0)) / 1000 > self.clock()

    def beat(self, info: dict) -> None:
        self.relay.call("PUT", "beat", self.seal.seal({**info, "at": int(self.clock() * 1000)}, "beat", "beat"))

    def step(self) -> int:
        pending = self.relay.call("GET", "req") or {}
        for rid in sorted(pending, key=lambda name: name):
            self.accept(rid, pending[rid])
            self.relay.call("DELETE", f"req/{quote(rid)}")
        return len(pending)

    def run(self, info: dict, state=lambda **_: None, stop: threading.Event | None = None) -> str:
        stop = stop or threading.Event()
        last_beat, last_request, failures = 0.0, self.clock(), 0
        while not stop.is_set():
            try:
                if self.clock() - last_beat >= BEAT_S:
                    if not self.session_open():
                        return "CLOSED"
                    self.beat(info)
                    last_beat = self.clock()
                    state(state="CONNECTED")
                if self.step():
                    last_request = self.clock()
                failures = 0
            except PermissionError:
                return "CLOSED"
            except CloudError as error:
                failures += 1
                state(state="RECONNECTING", detail=str(error))
                if failures > 60:
                    return "LOST"
                stop.wait(min(30, failures))
                continue
            busy = self.active or self.clock() - last_request < 60
            stop.wait(POLL_ACTIVE_S if busy else POLL_IDLE_S)
        return "STOPPED"


class DirectTransport:
    """The Pair transport's contract, calling the same agent in this process (the worker already is on the notebook host)."""

    kind = "molab-cloud"

    def __init__(self):
        self.last_round_trip_s: float | None = None

    def call(self, action: str, params: dict | None = None, timeout: float | None = None) -> dict:
        from . import molab_agent
        from .molab_bridge import BridgeError, scrub

        if action not in molab_agent.ACTIONS:
            raise BridgeError("unknown bridge action")
        started = time.monotonic()
        try:
            result = getattr(molab_agent, action)(dict(params or {}))
        except molab_agent.Refused as error:
            raise BridgeError("the bridge agent refused: " + scrub(str(error))) from None
        except Exception as error:
            raise BridgeError(f"the bridge agent failed: {type(error).__name__}") from None
        self.last_round_trip_s = round(time.monotonic() - started, 2)
        return json.loads(json.dumps(result))


def serve(code: str, workspace: str = f"{ROOT}/workspace", stop: threading.Event | None = None, state=lambda **_: None) -> str:
    """Run the worker in this process until the session is closed. Blocks."""
    from .. import __version__
    from .api import create_server
    from .molab_bridge import MolabBridge, PairChatEngine

    connect = parse_code(code)
    bridge = MolabBridge(DirectTransport())
    os.makedirs(workspace, exist_ok=True)
    server, guard = create_server(workspace, port=0, chat_engine=PairChatEngine(bridge, "Qwen/Qwen3.5-4B"), bridge=bridge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        worker = Worker(Relay(connect), Seal(connect), server.server_address[1], guard.token)
        return worker.run({"schema": SCHEMA, "sdk": __version__}, state=state, stop=stop)
    finally:
        server.shutdown()
        server.server_close()


# -- notebook control -------------------------------------------------------------------------------------------------------------------
def _state_path() -> str:
    return f"{ROOT}/state.json"


def _write_state(**values) -> None:
    os.makedirs(ROOT, exist_ok=True)
    temporary = f"{_state_path()}.{os.getpid()}.tmp"
    with open(temporary, "w") as handle:
        json.dump({"pid": os.getpid(), "ts": time.time(), **values}, handle)
    os.replace(temporary, _state_path())


def status() -> dict:
    """What the detached worker last reported. Contains no secret."""
    try:
        with open(_state_path()) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {"state": "NOT_STARTED"}
    try:
        with open(f"/proc/{int(data['pid'])}/cmdline", "rb") as handle:
            alive = b"cloud_worker" in handle.read()
    except (OSError, KeyError, ValueError):
        alive = False
    if not alive and data.get("state") in ("STARTING", "CONNECTED", "RECONNECTING"):
        data["state"] = "STOPPED"
    return data


def stop() -> dict:
    current = status()
    if current.get("state") in ("STARTING", "CONNECTED", "RECONNECTING"):
        try:
            os.kill(int(current["pid"]), signal.SIGTERM)
        except OSError:
            pass
        _write_state(state="STOPPED")
    return {"state": "STOPPED"}


def start(code: str) -> dict:
    """Start (or replace) the detached worker. The code goes through stdin: it is not in the process list, the environment or a file."""
    parse_code(code)   # fail here, visibly, on a bad code
    stop()
    os.makedirs(ROOT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|_KEY$", k)}
    with open(f"{ROOT}/worker.log", "a") as log:
        process = subprocess.Popen([sys.executable, "-m", "atalla.runtime.cloud_worker"], stdin=subprocess.PIPE, stdout=log, stderr=log,
                                   env=env, start_new_session=True, cwd=ROOT, text=True)
    process.stdin.write(code.strip() + "\n")
    process.stdin.close()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = status()
        if current.get("pid") == process.pid and current.get("state") != "STARTING":
            return current
        if process.poll() is not None:
            return {"state": "FAILED", "detail": f"the worker ended; see {ROOT}/worker.log"}
        time.sleep(0.5)
    return status()


def main() -> None:
    code = sys.stdin.readline()
    _write_state(state="STARTING")
    try:
        outcome = serve(code, state=_write_state)
    except CloudError as error:
        _write_state(state="FAILED", detail=str(error))
        raise SystemExit(1) from None
    _write_state(state=outcome)


__all__ = ["Connect", "CloudError", "DirectTransport", "Relay", "Seal", "Worker", "allowed", "parse_code", "serve", "start", "status", "stop"]

if __name__ == "__main__":
    main()
