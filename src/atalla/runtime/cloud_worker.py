"""molab cloud mode: a worker on the GPU notebook host that serves Studio with no computer of the user's in between.

Topology: Studio (browser) <-> Firebase Realtime Database (relay, ciphertext only) <-> this worker (outbound HTTPS only) -> the Atalla runtime
on the worker's own loopback -> the same allowlisted molab agent used in Pair mode -> the GPU. Nothing listens on a public port.

Security model:
  * the signed-in Studio user creates a session ``relay/<uid>/<sid>`` with an expiry and shows a one-time connect code;
  * the code carries a random 256-bit key that is NEVER written to the database; every request and answer is AES-256-GCM sealed with it, bound to
    the user, session, direction, request id and sequence number, so the database operator can neither read nor forge them;
  * only the signed-in owner may create requests (database rules). The worker signs in to Firebase anonymously and may use a session only after
    presenting a proof derived from the connect key, which the database rules compare with a value only the owner can read: knowing the session
    path gives no read, write or delete. The worker holds no owner, Google, Pair or Hugging Face credential;
  * only the runtime's own typed routes are served; there is no shell, code or path operation;
  * deleting the session in Studio (or its expiry) stops the worker.

The connect code is a secret: paste it into the password field of the notebook, never into a cell.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import json
import os
import re
import signal
import subprocess
import queue
import sys
import tempfile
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
API_KEY = re.compile(r"^[A-Za-z0-9_-]{6,80}$")
DATABASE_HOSTS = (".firebaseio.com", ".firebasedatabase.app")
MAX_REQUEST_AGE_S = 300
MAX_RESPONSE = 4_000_000
FRAME = 200_000
POLL_ACTIVE_S, POLL_IDLE_S, BEAT_S = 0.4, 2.0, 10.0
# Streamed answers: the first bytes leave at once; later small fragments are coalesced for at most STREAM_WINDOW_S or STREAM_FLUSH_BYTES.
STREAM_WINDOW_S = float(os.environ.get("ATALLA_RELAY_WINDOW_S", "0.1"))
STREAM_FLUSH_BYTES = int(os.environ.get("ATALLA_RELAY_FLUSH_BYTES", "8192"))
STREAM_QUEUE = 64   # bounded: a slow database makes the reader wait (backpressure to the runtime), never grow without limit
EXCLUDED = {"session_rotate"}   # canonical names (see canonical_route)


def canonical_route(route: str) -> str:
    """The identity the runtime dispatches on: ``api.handler_for`` maps both ``/`` and ``-`` to ``_``, so every policy check
    (allowlist, exclusions, destructive refusal) must compare this form and never the literal spelling."""
    return route.replace("/", "_").replace("-", "_")


class CloudError(Exception):
    """Messages never contain the connect code, the key or a session path."""


@dataclass(frozen=True)
class Connect:
    database: str
    uid: str
    sid: str
    key: bytes
    api_key: str = ""   # the web app's public API key, used only for the worker's anonymous sign-in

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
        api_key = str(data["a"])
    except (ValueError, KeyError, TypeError):
        raise CloudError("the connect code is damaged; copy it again from Studio") from None
    if not ID.match(uid) or not SID.match(sid) or len(key) != 32 or not API_KEY.match(api_key):
        raise CloudError("the connect code is damaged; copy it again from Studio")
    return Connect(_database(database), uid, sid, key, api_key)


def claim_proof(connect: Connect) -> str:
    """What the owner stored for the rules to compare: derived from the key, useless for reading or forging messages."""
    digest = hmac.new(connect.key, f"{SCHEMA}|claim|{connect.uid}|{connect.sid}".encode(), hashlib.sha256).digest()
    return _b64(digest)


class Identity:
    """The worker's anonymous Firebase account: an id token, refreshed before it expires. Nothing is written to disk."""

    def __init__(self, api_key: str, clock=time.time):
        self.api_key, self.clock, self._lock = api_key, clock, threading.Lock()
        self.uid, self._token, self._refresh, self._expires = "", "", "", 0.0

    def _post(self, host: str, path: str, body: str, content_type: str) -> dict:
        emulator = os.environ.get("ATALLA_AUTH_EMULATOR") if os.environ.get("ATALLA_RELAY_EMULATOR") == "1" else None
        if emulator:
            connection, path = http.client.HTTPConnection(emulator, timeout=30), f"/{host}{path}"
        else:
            connection = http.client.HTTPSConnection(host, timeout=30)
        try:
            connection.request("POST", f"{path}?key={quote(self.api_key)}", body, {"Content-Type": content_type})
            response = connection.getresponse()
            data = json.loads(response.read() or b"{}")
        except (OSError, ValueError, http.client.HTTPException):
            raise CloudError("sign-in for the worker did not answer") from None
        finally:
            connection.close()
        if response.status != 200:
            raise CloudError(f"the worker could not sign in (HTTP {response.status}); the project must allow anonymous sign-in")
        return data

    def token(self) -> str:
        with self._lock:
            if self.clock() < self._expires - 300:
                return self._token
            if self._refresh:
                data = self._post("securetoken.googleapis.com", "/v1/token", f"grant_type=refresh_token&refresh_token={quote(self._refresh)}",
                                  "application/x-www-form-urlencoded")
                self._token, self._refresh, self.uid = data["id_token"], data["refresh_token"], data["user_id"]
                lifetime = data["expires_in"]
            else:
                data = self._post("identitytoolkit.googleapis.com", "/v1/accounts:signUp", '{"returnSecureToken":true}', "application/json")
                self._token, self._refresh, self.uid = data["idToken"], data["refreshToken"], data["localId"]
                lifetime = data["expiresIn"]
            self._expires = self.clock() + float(lifetime)
            return self._token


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

    def __init__(self, connect: Connect, identity: Identity | None = None):
        parts = urlsplit(connect.database)
        self._parts, self._local, self.identity = parts, threading.local(), identity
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
        query = self._namespace
        if self.identity is not None:   # sent to the database host only, over TLS; this process logs no request line
            query = f"{query}{'&' if query else '?'}auth={quote(self.identity.token())}"
        for attempt in (1, 2):
            connection = self._connection()
            try:
                connection.request(method, f"{self.base}/{path}.json{query}", body, {"Content-Type": "application/json"})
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


    def watch(self, wake: threading.Event, stop: threading.Event) -> None:
        """Wake the worker the moment a request is written. This is a hint only: the polling loop still reads and authenticates every request,
        so a dropped stream, an expired token or a refused listener costs latency, never correctness. Reconnects with bounded backoff."""
        failures = 0
        while not stop.is_set():
            kind = http.client.HTTPSConnection if self._parts.scheme == "https" else http.client.HTTPConnection
            connection = kind(self._parts.hostname, self._parts.port, timeout=75)
            try:
                query = self._namespace
                if self.identity is not None:
                    query = f"{query}{'&' if query else '?'}auth={quote(self.identity.token())}"
                connection.request("GET", f"{self.base}/req.json{query}", headers={"Accept": "text/event-stream"})
                response = connection.getresponse()
                if response.status != 200 or "event-stream" not in (response.getheader("Content-Type") or ""):
                    raise OSError(f"HTTP {response.status}")
                failures, started, event = 0, time.monotonic(), ""
                while not stop.is_set() and time.monotonic() - started < 45 * 60:   # tokens last an hour: reconnect before they expire
                    line = response.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", "replace").strip()
                    if text.startswith("event:"):
                        event = text[6:].strip()
                    elif text.startswith("data:") and event in ("put", "patch"):
                        payload = text[5:].strip()
                        if payload and '"data":null' not in payload.replace(" ", ""):
                            wake.set()
            except (OSError, http.client.HTTPException, ValueError, CloudError, PermissionError):
                failures += 1
            finally:
                connection.close()
            stop.wait(min(60, 0.5 * 2 ** min(failures, 7)) if failures else 0.2)


def allowed(method: str, path: str) -> bool:
    """Only the typed routes the Atalla runtime implements."""
    from .api import Runtime

    match = ROUTE.match(path)
    if method not in ("GET", "POST") or not match:
        return False
    name = canonical_route(match.group(1))
    if name in EXCLUDED:
        return False
    if (method, name) in (("POST", "chat_stream"), ("GET", "download")):
        return True
    return name.isidentifier() and hasattr(Runtime, f"{method.lower()}_{name}")


def refused(method: str, path: str, body) -> str | None:
    """Direct destructive operations never travel the relay: freeing GPU memory or the model remotely goes through workflows/plan then workflows/start
    with the one-use confirmation, which re-checks the exact targets. Local Python callers of the SDK keep their own documented semantics."""
    match = ROUTE.match(path)
    route = canonical_route(match.group(1)) if match else ""
    if method != "POST":
        return None
    try:
        payload = json.loads(body) if isinstance(body, str) and body else {}
    except ValueError:
        return None   # the runtime rejects invalid JSON itself
    payload = payload if isinstance(payload, dict) else {}
    direct = (route == "workspace_shutdown" or route == "gpu_model_unload"
              or (route == "workspace_model" and payload.get("action") == "unload")
              or (route == "workspace_data" and payload.get("method") == "release"))
    return "freeing GPU memory remotely needs a confirmed plan: use workflows/plan, then workflows/start with its token" if direct else None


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

    def _stream(self, rid: str, response, kind: str, seq: int) -> int:
        """Relay an event stream. A reader thread drains the runtime continuously (so a slow database write never stalls generation until the
        bounded queue is full); the first chunk is sent immediately, later ones are coalesced for STREAM_WINDOW_S / STREAM_FLUSH_BYTES. Bytes are
        passed through unchanged and in order, the terminal frame always follows every pending byte, and an abort stops both sides."""
        chunks: queue.Queue = queue.Queue(maxsize=STREAM_QUEUE)
        end = object()

        def read() -> None:
            try:
                while rid not in self.aborted:
                    chunk = response.read1(FRAME)
                    if not chunk:
                        break
                    while rid not in self.aborted:
                        try:
                            chunks.put(chunk, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except (OSError, http.client.HTTPException, ValueError):
                pass
            finally:
                while True:   # the consumer may have gone away on abort: never block forever on the sentinel
                    try:
                        chunks.put(end, timeout=0.5)
                        return
                    except queue.Full:
                        if rid in self.aborted:
                            return

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        immediate = 4   # the first chunks (response head, first text) are never held back; the cap stops a stream without text from staying eager
        try:
            while rid not in self.aborted:
                item = chunks.get()
                if item is end:
                    break
                pending, finished = [item], False
                if immediate <= 0:
                    deadline, size = time.monotonic() + STREAM_WINDOW_S, len(item)
                    while size < STREAM_FLUSH_BYTES:
                        wait = deadline - time.monotonic()
                        if wait <= 0:
                            break
                        try:
                            more = chunks.get(timeout=wait)
                        except queue.Empty:
                            break
                        if more is end:
                            finished = True
                            break
                        pending.append(more)
                        size += len(more)
                self._emit(rid, seq, response.status, kind, b"".join(pending), False)
                seq += 1
                immediate = 0 if b"event: delta" in pending[0] or any(b"event: delta" in c for c in pending) else immediate - 1
                if finished:
                    break
            if rid not in self.aborted:
                self._emit(rid, seq, response.status, kind, b"", True)
                seq += 1
        finally:
            reader.join(timeout=1)
        return seq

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
                reason = refused(method, path, body)
                if reason:
                    return self._error(rid, 403, reason)
                headers = {"Authorization": f"Bearer {self.token}"}
                if method == "POST":
                    headers["Content-Type"] = "application/json"
                connection.request(method, f"/api/{path}", body.encode() if isinstance(body, str) else None, headers)
                response = connection.getresponse()
                kind = response.getheader("Content-Type") or "application/octet-stream"
                if kind.startswith("text/event-stream"):
                    seq = self._stream(rid, response, kind, seq)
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
        wake = threading.Event()
        if hasattr(self.relay, "watch"):
            threading.Thread(target=self.relay.watch, args=(wake, stop), daemon=True).start()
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
            wake.wait(POLL_ACTIVE_S if busy else POLL_IDLE_S)   # a written request ends an idle wait at once
            wake.clear()
            if stop.is_set():
                break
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
    identity = Identity(connect.api_key)
    relay = Relay(connect, identity)
    identity.token()
    try:
        relay.call("PUT", "worker", {"uid": identity.uid, "proof": claim_proof(connect)})
    except PermissionError:
        raise CloudError("this connect code no longer opens a session; create a new one in Studio") from None
    bridge = MolabBridge(DirectTransport())
    os.makedirs(workspace, exist_ok=True)
    from ..session import DEFAULT_ROOT, GpuSession
    from ..session.chat import AdaptiveEngine

    # a persistent session on this host owns the model: chat uses it. Without one, the worker behaves as before.
    session = GpuSession(os.environ.get("ATALLA_SESSION_ROOT", DEFAULT_ROOT))
    # chosen per call, not once: a relay started before the session (or outliving it) follows the session, and says OFFLINE while there is none
    engine = AdaptiveEngine(session, PairChatEngine(bridge, "Qwen/Qwen3.5-4B"))
    backend = os.environ.get("ATALLA_RUNTIME_SERVER", "legacy")   # 'asgi' needs the runtime-api extra; the default stays the stdlib server
    server, guard = create_server(workspace, port=0, chat_engine=engine, bridge=bridge, session=session, backend=backend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # measured identity (the class actually serving, not the requested setting): lets harnesses fail if the backend differs
    print(f"atalla-runtime backend={'asgi' if hasattr(server, 'wait_ready') else 'legacy'}", file=sys.stderr, flush=True)
    if hasattr(server, "wait_ready") and not server.wait_ready():
        raise CloudError("the ASGI runtime did not become ready")
    try:
        worker = Worker(relay, Seal(connect), server.server_address[1], guard.token)
        return worker.run({"schema": SCHEMA, "sdk": __version__}, state=state, stop=stop)
    finally:
        server.shutdown()
        server.server_close()


# -- notebook control -------------------------------------------------------------------------------------------------------------------
def _state_path() -> str:
    return f"{ROOT}/state.json"


def identity() -> dict:
    """What this process is actually running (never a request): lets a notebook confirm the source and backend that serve Studio."""
    import atalla

    return {"sdk": atalla.__version__, "source": os.path.dirname(os.path.abspath(atalla.__file__)), "python": sys.version.split()[0],
            "backend": os.environ.get("ATALLA_RUNTIME_SERVER", "legacy")}


def _write_state(**values) -> None:
    os.makedirs(ROOT, exist_ok=True)
    temporary = f"{_state_path()}.{os.getpid()}.tmp"
    with open(temporary, "w") as handle:
        json.dump({"pid": os.getpid(), "ts": time.time(), **identity(), **values}, handle)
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


BACKENDS = ("legacy", "asgi")
_PROBE = {
    "legacy": ["cryptography"],
    "asgi": ["pydantic", "pydantic_core", "pydantic_core._pydantic_core", "fastapi", "uvicorn", "anyio", "cryptography"],
}
_PROBE_CODE = """
import importlib, json, os, sys
mods = json.loads(sys.argv[1]); out = {"ok": True, "python": sys.version.split()[0], "abi": sys.implementation.cache_tag}
for name in mods:
    try:
        importlib.import_module(name)
    except BaseException as error:   # a missing native extension is a ModuleNotFoundError, a wrong ABI an ImportError
        out.update(ok=False, module=name, error=type(error).__name__ + ": " + str(error)[:300]); break
if out["ok"]:
    try:
        import atalla
        from atalla.runtime import cloud_worker
        out["source"] = os.path.dirname(os.path.abspath(atalla.__file__)); out["sdk"] = atalla.__version__
        if "pydantic" in mods:
            import pydantic
            class _Probe(pydantic.BaseModel):
                n: int
            out["pydantic"] = pydantic.VERSION; assert _Probe(n="3").n == 3
    except BaseException as error:
        out.update(ok=False, module="atalla", error=type(error).__name__ + ": " + str(error)[:300])
print(json.dumps(out))
"""


def preflight(backend: str = "legacy", timeout: float = 60.0) -> dict:
    """Can a worker with this backend start HERE? Runs in a separate interpreter with this process's environment, touching neither Firebase nor
    the GPU session. It names the first module that fails (for example a native extension that is missing or built for another Python)."""
    if backend not in BACKENDS:
        return {"ok": False, "backend": backend, "error": f"backend must be one of {BACKENDS}"}
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE_CODE, json.dumps(_PROBE[backend])], capture_output=True, text=True,
                              timeout=timeout, cwd=tempfile.gettempdir())
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "backend": backend, "error": f"the preflight could not run: {type(error).__name__}"}
    return {**found, "backend": backend}


def start(code: str, backend: str | None = None) -> dict:
    """Start (or replace) the detached worker. The code goes through stdin: it is not in the process list, the environment or a file.

    The replacement is checked first (code format, then a preflight of the chosen backend in a separate interpreter): a usable worker is only
    stopped once its successor is known to be able to start. The backend is never changed silently: a failed preflight is reported as FAILED."""
    parse_code(code)   # fail here, visibly, on a bad code
    chosen = backend or os.environ.get("ATALLA_RUNTIME_SERVER", "legacy")
    checked = preflight(chosen)
    if not checked["ok"]:
        return {"state": "FAILED", "detail": f"the {chosen} backend cannot start here: {checked.get('module', '?')}: {checked.get('error', '')}. "
                                              f"The running worker (if any) was left untouched. Fix the install, or choose backend='legacy' explicitly.",
                "preflight": checked}
    stop()
    os.makedirs(ROOT, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|_KEY$", k)}
    env["ATALLA_RUNTIME_SERVER"] = chosen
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


__all__ = ["Connect", "CloudError", "DirectTransport", "Identity", "Relay", "Seal", "Worker", "allowed", "claim_proof", "parse_code", "serve", "start", "status", "stop"]

if __name__ == "__main__":
    main()
