"""Chat transport over the real loopback runtime (stdlib HTTP client, MOCKED engine). CPU only; no model is loaded."""
import http.client
import json
import threading
import time

import pytest

from atalla.inference import FakeInferenceEngine
from atalla.inference.protocol import ChatDelta
from atalla.runtime.api import create_server

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class SlowEngine(FakeInferenceEngine):
    """MOCKED; yields one token then waits so a test can disconnect, cancel or collide a second request."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.first = threading.Event()
        self.cancelled_ids = []

    def stream(self, request):
        yield ChatDelta(request_id=request.request_id, index=0, text="one ", provenance="MOCKED")
        self.first.set()
        for i in range(1, 200):
            if self.gate.wait(0.02) or request.request_id in self._cancelled:
                break
            yield ChatDelta(request_id=request.request_id, index=i, text="x ", provenance="MOCKED")

    def cancel(self, request_id):
        self.cancelled_ids.append(request_id)
        super().cancel(request_id)


def start(tmp_path, engine):
    server, guard = create_server(tmp_path / "ws", 0, None, (), chat_engine=engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, guard, server.server_address[1]


def call(port, token, method, path, body=None, host=None, origin=None, read=True):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    headers = {"Content-Type": "application/json", "Host": host or f"127.0.0.1:{port}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if origin:
        headers["Origin"] = origin
    conn.request(method, path, json.dumps(body) if body is not None else None, headers)
    response = conn.getresponse()
    return (conn, response) if not read else (response.status, response.read(), dict(response.getheaders()))


def chat_body(rid, text="hello", **kw):
    return {"request_id": rid, "workspace_id": "default", "model_id": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 16, **kw}


def events(raw: bytes):
    out = []
    for block in raw.decode().strip().split("\n\n"):
        event, data = block.split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


@pytest.fixture
def mock(tmp_path):
    server, guard, port = start(tmp_path, FakeInferenceEngine())
    yield port, guard
    server.shutdown(); server.server_close()


def test_without_an_engine_the_chat_is_offline_and_refuses(tmp_path):
    server, guard, port = start(tmp_path, None)
    try:
        status, raw, _ = call(port, guard.token, "GET", "/api/chat/status")
        data = json.loads(raw)
        assert status == 200 and data["state"] == "OFFLINE" and data["provenance"] == "UNVERIFIED"
        assert {p["id"]: p["state"] for p in data["providers"]}["remote-serving-host"] == "NOT_CONFIGURED"
        assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000001"))[0] == 503
    finally:
        server.shutdown(); server.server_close()


def test_status_labels_the_mock_and_lists_pinned_models_without_claiming_vllm(mock):
    port, guard = mock
    data = json.loads(call(port, guard.token, "GET", "/api/chat/status")[1])
    assert data["provenance"] == "MOCKED" and data["backend"] == "fake" and data["providers"][0]["id"] == "mock"
    model = data["models"][0]
    assert model["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775" and model["validated"] is False
    assert model["validated_backends"] == ["transformers-reference", "vllm"] and model["validated"] is False
    assert "dataset_profile" in data["tools"] and data["tools"]["pipeline_draft_save"]["mutating"] is True


def test_stream_is_ordered_sse_and_every_event_is_labeled_mocked(mock):
    port, guard = mock
    status, raw, headers = call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000002"))
    assert status == 200 and headers["Content-Type"].startswith("text/event-stream") and headers["Cache-Control"] == "no-store"
    ev = events(raw)
    assert [e for e, _ in ev][0] == "status" and [e for e, _ in ev][-1] == "done"
    assert [d["seq"] for _, d in ev] == list(range(len(ev))) and all(d["schema"] == "atalla.chat-event/1" for _, d in ev)
    assert all(d["provenance"] == "MOCKED" for _, d in ev) and "".join(d["text"] for e, d in ev if e == "delta") == "This is a mocked reply."


def test_security_gates(mock):
    port, guard = mock
    assert call(port, None, "POST", "/api/chat/stream", chat_body("req-00000003"))[0] == 401
    assert call(port, "wrong", "GET", "/api/chat/status")[0] == 401
    assert call(port, guard.token, "GET", "/api/chat/status", host="evil.example")[0] == 403          # DNS rebinding
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000004"), origin="http://evil.example")[0] == 403
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000005", workspace_id="other"))[0] == 403
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000006", model_id="evil/model"))[0] == 422
    assert call(port, guard.token, "POST", "/api/chat/stream", {"request_id": "x"})[0] == 422
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000007", trust_remote_code=True))[0] == 422   # unknown field rejected


def test_request_ids_are_single_use(mock):
    port, guard = mock
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000008"))[0] == 200
    assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000008"))[0] == 409


def test_second_generation_is_refused_while_one_runs_and_disconnect_cancels_the_engine(tmp_path):
    engine = SlowEngine()
    server, guard, port = start(tmp_path, engine)
    try:
        import socket
        payload = json.dumps(chat_body("req-00000009")).encode()
        raw = socket.create_connection(("127.0.0.1", port), timeout=10)
        raw.sendall(b"POST /api/chat/stream HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nAuthorization: Bearer %s\r\nContent-Length: %d\r\n\r\n%s"
                    % (port, guard.token.encode(), len(payload), payload))
        assert b"200" in raw.recv(4096).split(b"\r\n")[0] and engine.first.wait(5)
        assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000010"))[0] == 429      # backpressure: one at a time
        assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000010"))[0] == 429      # refused as busy, not as a reused id
        raw.close()                                                                                          # the browser tab goes away
        deadline = time.time() + 10
        while time.time() < deadline and "req-00000009" not in engine.cancelled_ids:
            time.sleep(0.05)
        assert "req-00000009" in engine.cancelled_ids
        engine.gate.set()
        deadline = time.time() + 10                                                                          # the slot must be free again
        while time.time() < deadline and call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000011"))[0] != 200:
            time.sleep(0.1)
        assert call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000012"))[0] == 200
    finally:
        engine.gate.set(); server.shutdown(); server.server_close()


def test_explicit_cancel_ends_the_stream_early_with_finish_cancelled(tmp_path):
    engine = SlowEngine()
    server, guard, port = start(tmp_path, engine)
    try:
        conn, response = call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000013"), read=False)
        assert engine.first.wait(5)
        assert json.loads(call(port, guard.token, "POST", "/api/chat/cancel", {"request_id": "req-00000013"})[1])["cancelled"] is True
        ev = events(response.read())
        assert ev[-1][0] == "done" and ev[-1][1]["finish"] == "cancelled" and len(ev) < 30
    finally:
        engine.gate.set(); server.shutdown(); server.server_close()


def test_tool_proposals_need_approval_are_single_use_and_never_execute(mock):
    port, guard = mock
    ev = events(call(port, guard.token, "POST", "/api/chat/stream",
                     chat_body("req-00000014", "Which columns have missing values? Then save a rule.", dataset_ids=["tickets"]))[1])
    proposals = {d["proposal"]["tool"]: d["proposal"] for e, d in ev if e == "proposal"}
    assert set(proposals) == {"dataset_profile", "pipeline_draft_save"} and proposals["pipeline_draft_save"]["mutating"] is True
    assert all(p["requires_confirmation"] for p in proposals.values()) and all(d["provenance"] == "MOCKED" for e, d in ev)
    pid = proposals["pipeline_draft_save"]["proposal_id"]
    denied = json.loads(call(port, guard.token, "POST", "/api/chat/approve", {"proposal_id": proposals["dataset_profile"]["proposal_id"], "approved": False, "workspace_id": "default"})[1])
    assert denied["decision"] == "REJECTED" and denied["executed"] is False
    ok = json.loads(call(port, guard.token, "POST", "/api/chat/approve", {"proposal_id": pid, "approved": True, "workspace_id": "default"})[1])
    assert ok["decision"] == "APPROVED" and ok["executed"] is False and ok["mutating"] is True
    assert call(port, guard.token, "POST", "/api/chat/approve", {"proposal_id": pid, "approved": True, "workspace_id": "default"})[0] == 404     # replay
    assert call(port, guard.token, "POST", "/api/chat/approve", {"proposal_id": "nope", "approved": True, "workspace_id": "default"})[0] == 404


def test_approval_from_another_workspace_is_rejected(mock):
    port, guard = mock
    ev = events(call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000015", "missing values?", dataset_ids=["t"]))[1])
    pid = next(d["proposal"]["proposal_id"] for e, d in ev if e == "proposal")
    res = json.loads(call(port, guard.token, "POST", "/api/chat/approve", {"proposal_id": pid, "approved": True, "workspace_id": "someone-else"})[1])
    assert res["decision"] == "REJECTED" and res["executed"] is False


def test_no_proposals_without_opted_in_dataset_context(mock):
    port, guard = mock
    ev = events(call(port, guard.token, "POST", "/api/chat/stream", chat_body("req-00000016", "missing values? save a rule"))[1])
    assert not [e for e, _ in ev if e == "proposal"]


def test_done_event_reports_exact_tokens_or_null_and_chunks_separately():
    import json as _json

    from atalla.inference.transport import ChatService

    class Counted:
        def __init__(self, tokens):
            self.tokens = tokens

        def health(self):
            from atalla.inference.protocol import RuntimeHealth
            return RuntimeHealth(state="READY", provenance="UNVERIFIED", backend="vllm", detail="x")

        def stream(self, request):
            from atalla.inference.protocol import ChatDelta
            for i, t in enumerate(["a", "b", "c"]):
                yield ChatDelta(request_id=request.request_id, index=i, text=t, provenance="UNVERIFIED")

        def token_count(self, _r):
            return self.tokens

        def cancel(self, _r):
            pass

    from atalla.inference.protocol import ChatRequest
    for tokens in (41, None):
        transport = ChatService(Counted(tokens))
        req = ChatRequest(request_id="req-token-0001", workspace_id="w", model_id=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=8)
        transport.acquire(req.request_id)
        frames = [f.decode() for f in transport.stream(req)]
        done = _json.loads(frames[-1].split("data: ", 1)[1])
        assert done["tokens"] == tokens and done["chunks"] == 3
