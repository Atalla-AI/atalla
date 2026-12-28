"""molab cloud mode: sealing, the route allowlist and the worker against the real runtime, with an in-memory relay (CPU only)."""

import base64
import json
import threading
import time

import pytest

pytest.importorskip("cryptography")

from atalla.runtime import cloud_worker as cloud  # noqa: E402
from atalla.runtime.api import create_server  # noqa: E402

DB = "https://atalla-381f1-default-rtdb.firebaseio.com"


def code(key=b"k" * 32, database=DB, uid="user-12345678", sid="s" * 43):
    body = {"u": uid, "s": sid, "k": base64.urlsafe_b64encode(key).decode().rstrip("="), "d": database, "a": "public-web-key"}
    return cloud.CODE_PREFIX + base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")


def test_parse_code_accepts_firebase_only_and_hides_the_key():
    connect = cloud.parse_code(code())
    assert connect.key == b"k" * 32 and "kkk" not in repr(connect)
    for bad in ("x", code(database="https://evil.example"), code(database="http://127.0.0.1:9000"), code(key=b"short"), code(sid="../x" * 12)):
        with pytest.raises(cloud.CloudError):
            cloud.parse_code(bad)


def test_seal_binds_key_direction_request_and_sequence():
    seal = cloud.Seal(cloud.parse_code(code()))
    message = seal.seal({"a": 1}, "res", "request-1", 2)
    assert seal.open(message, "res", "request-1", 2) == {"a": 1}
    for kind, rid, seq in (("req", "request-1", 2), ("res", "request-2", 2), ("res", "request-1", 3)):
        with pytest.raises(cloud.CloudError):
            seal.open(message, kind, rid, seq)
    with pytest.raises(cloud.CloudError):
        cloud.Seal(cloud.parse_code(code(key=b"j" * 32))).open(message, "res", "request-1", 2)


def test_only_typed_runtime_routes_are_served():
    assert cloud.allowed("GET", "health") and cloud.allowed("POST", "chat/stream") and cloud.allowed("GET", "gpu/jobs?id=abc")
    for method, path in (("POST", "session/rotate"), ("GET", "../etc/passwd"), ("DELETE", "health"), ("GET", "_chat"), ("POST", "gpu/status"),
                         ("GET", "http://x"), ("POST", "shell"),
                         # alternate spellings the runtime dispatcher folds onto the same handler
                         ("POST", "session-rotate"), ("POST", "session_rotate"), ("POST", "session/rotate?x=1")):
        assert not cloud.allowed(method, path), path


def test_every_accepted_spelling_of_a_destructive_route_is_refused():
    import json
    from atalla.runtime.api import handler_for, Runtime
    spellings = {"workspace/shutdown": {"confirm": "SHUTDOWN"}, "gpu/model/unload": {}, "workspace/model": {"action": "unload"},
                 "workspace/data": {"method": "release", "params": {}}}
    for route, body in spellings.items():
        folded = route.replace("/", "_")
        variants = {route, route.replace("/", "-"), folded, route.replace("/", "-", 1), route + "?a=1"}
        for variant in variants:
            if not cloud.allowed("POST", variant):
                continue   # not served at all is also safe
            runtime_handler = handler_for(Runtime, "post", "/api/" + variant.split("?")[0])
            assert runtime_handler is not None, variant   # accepted by the allowlist implies the runtime would serve it
            assert cloud.refused("POST", variant, json.dumps(body)), variant


class MemoryRelay:
    def __init__(self):
        self.data, self.lock, self.closed = {}, threading.Lock(), False

    def call(self, method, path, value=None):
        with self.lock:
            if method == "PUT":
                self.data[path] = value
            elif method == "DELETE":
                self.data.pop(path, None)
            elif path == "meta":
                return None if self.closed else {"expiresAt": (time.time() + 60) * 1000}
            elif path == "req":
                return {k[4:]: v for k, v in self.data.items() if k.startswith("req/")} or None
            return None

    def answer(self, seal, rid):
        frames = [seal.open(v, "res", rid, int(k.rsplit("/", 1)[1])) for k, v in sorted(self.data.items()) if k.startswith(f"res/{rid}/")]
        body = b"".join(base64.urlsafe_b64decode(f["data"] + "=" * (-len(f["data"]) % 4)) for f in frames)
        return frames[0]["status"], body


@pytest.fixture
def stack(tmp_path):
    server, guard = create_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    relay, seal = MemoryRelay(), cloud.Seal(cloud.parse_code(code()))
    yield relay, seal, cloud.Worker(relay, seal, server.server_address[1], guard.token)
    server.shutdown()
    server.server_close()


def ask(seal, method, path, body=None, age=0):
    return {"method": method, "path": path, "body": body, "issuedAt": (time.time() - age) * 1000}


def test_worker_serves_an_authentic_request_once(stack):
    relay, seal, worker = stack
    message = seal.seal(ask(seal, "GET", "health"), "req", "request-aaaa")
    worker.accept("request-aaaa", message).join(10)
    status, body = relay.answer(seal, "request-aaaa")
    assert status == 200 and json.loads(body)["status"] == "ok"
    assert worker.accept("request-aaaa", message) is None   # replay


def test_worker_drops_forged_and_stale_and_refuses_unlisted(stack):
    relay, seal, worker = stack
    forged = cloud.Seal(cloud.parse_code(code(key=b"j" * 32))).seal(ask(seal, "GET", "health"), "req", "request-bbbb")
    assert worker.accept("request-bbbb", forged) is None
    assert worker.accept("request-cccc", seal.seal(ask(seal, "GET", "health", age=3600), "req", "request-cccc")) is None
    assert not relay.data
    worker.accept("request-dddd", seal.seal(ask(seal, "POST", "session/rotate", "{}"), "req", "request-dddd")).join(10)
    assert relay.answer(seal, "request-dddd")[0] == 404


def test_loop_ends_when_the_session_is_closed(stack):
    relay, _, worker = stack
    relay.closed = True
    assert worker.run({}) == "CLOSED"


def test_direct_transport_runs_the_allowlisted_agent_only():
    from atalla.runtime.molab_bridge import BridgeError

    transport = cloud.DirectTransport()
    assert transport.call("hello", {})["protocol"] == 1
    with pytest.raises(BridgeError):
        transport.call("main", {})


def test_the_claim_proof_depends_on_the_key_and_session():
    one = cloud.claim_proof(cloud.parse_code(code()))
    assert len(one) == 43 and one != cloud.claim_proof(cloud.parse_code(code(key=b"j" * 32)))
    assert one != cloud.claim_proof(cloud.parse_code(code(sid="t" * 43)))


def test_identity_signs_in_once_and_refreshes_before_expiry(monkeypatch):
    calls, now = [], [1000.0]

    def post(self, host, path, body, content_type):
        calls.append(path)
        if path.endswith("signUp"):
            return {"idToken": "t1", "refreshToken": "r", "localId": "anon", "expiresIn": "3600"}
        return {"id_token": "t2", "refresh_token": "r2", "user_id": "anon", "expires_in": "3600"}

    monkeypatch.setattr(cloud.Identity, "_post", post)
    identity = cloud.Identity("public-web-key", clock=lambda: now[0])
    assert (identity.token(), identity.token()) == ("t1", "t1") and identity.uid == "anon"
    now[0] += 3400
    assert identity.token() == "t2" and calls == ["/v1/accounts:signUp", "/v1/token"]


def test_direct_destructive_routes_are_refused_over_the_relay():
    import json
    for path, body in (("workspace/data", {"method": "release", "params": {"object": "h1"}}), ("workspace/model", {"action": "unload"}),
                       ("workspace/shutdown", {"confirm": "SHUTDOWN"}), ("gpu/model/unload", {})):
        assert cloud.refused("POST", path, json.dumps(body)), path
    for path, body in (("workspace/data", {"method": "filter", "params": {}}), ("workspace/model", {"action": "load"}), ("workflows/start", {"workflow": {}}),
                       ("workflows/plan", {}), ("chat/stream", {})):
        assert cloud.refused("POST", path, json.dumps(body)) is None, path
    assert cloud.refused("GET", "workspace/status", None) is None and cloud.refused("POST", "workspace/data", "not json") is None


def test_worker_answers_403_for_direct_destructive_requests_and_never_calls_the_runtime(stack):
    relay, seal, worker = stack
    seen = []
    from atalla.runtime import api as runtime_api
    original = runtime_api.Runtime.post_workspace_data
    runtime_api.Runtime.post_workspace_data = lambda self, body: seen.append(body) or {}
    try:
        for i, (path, body) in enumerate((("workspace/data", {"method": "release", "params": {"object": "h1"}}), ("workspace/model", {"action": "unload"}),
                                          ("workspace/shutdown", {"confirm": "SHUTDOWN"}))):
            rid = f"request-gate{i}aa"
            worker.accept(rid, seal.seal(ask(seal, "POST", path, json.dumps(body)), "req", rid)).join(10)
            status, answer = relay.answer(seal, rid)
            assert status == 403 and b"workflows/plan" in answer
        assert seen == []
    finally:
        runtime_api.Runtime.post_workspace_data = original
