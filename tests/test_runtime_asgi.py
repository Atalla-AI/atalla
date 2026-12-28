"""The FastAPI backend must answer exactly like the stdlib server for the same Runtime (CPU only, real sockets, real uvicorn)."""
import http.client
import json
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from atalla.runtime.api import create_server  # noqa: E402


class Fake:
    """A chat engine that streams three tokens."""
    name = "mock"

    def status(self):
        return {"state": "READY", "model_id": "mock"}


def start(backend, tmp_path, **kw):
    server, guard = create_server(tmp_path, port=0, backend=backend, allow_origins=("https://studio.example",), **kw)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if backend == "asgi":
        assert server.wait_ready()
    return server, guard


@pytest.fixture(params=["legacy", "asgi"])
def stack(request, tmp_path):
    server, guard = start(request.param, tmp_path)
    yield request.param, server.server_address[1], guard
    server.shutdown()
    server.server_close()


def call(port, method, path, token=None, body=None, headers=None, raw=None, host=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    if host:
        h["Host"] = host
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    connection.request(method, path, data, h)
    response = connection.getresponse()
    out = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return out


def test_health_capabilities_and_operations_are_served(stack):
    _, port, guard = stack
    status, headers, body = call(port, "GET", "/api/health", guard.token)
    assert status == 200 and json.loads(body)["status"] == "ok"
    assert {k.lower(): v for k, v in headers.items()}["x-content-type-options"] == "nosniff"
    assert call(port, "GET", "/api/operations", guard.token)[0] == 200
    assert call(port, "GET", "/api/capabilities", guard.token)[0] == 200


def test_guard_parity_token_host_origin_media_type_and_size(stack):
    _, port, guard = stack
    assert call(port, "GET", "/api/health")[0] == 401
    assert call(port, "GET", "/api/health", "wrong")[0] == 401
    assert call(port, "GET", "/api/health", guard.token, host="evil.example:80")[0] == 403
    assert call(port, "GET", "/api/health", guard.token, headers={"Origin": "https://evil.example"})[0] == 403
    status, headers, _ = call(port, "GET", "/api/health", guard.token, headers={"Origin": "https://studio.example"})
    assert status == 200 and {k.lower(): v for k, v in headers.items()}["access-control-allow-origin"] == "https://studio.example"
    assert call(port, "POST", "/api/pipelines/validate", guard.token, raw=b"x", headers={"Content-Type": "text/plain"})[0] == 415
    assert call(port, "POST", "/api/pipelines/validate", guard.token, raw=b"{not json")[0] == 400
    assert call(port, "POST", "/api/pipelines/validate", guard.token, raw=b"[1]")[0] == 400
    assert call(port, "GET", "/api/nope/nothing", guard.token)[0] == 404
    assert call(port, "POST", "/api/nope", guard.token, body={})[0] == 404
    assert call(port, "GET", "/api/session/rotate", guard.token)[0] == 404   # POST-only handler is not reachable with GET


def test_errors_keep_the_legacy_envelope_and_asgi_adds_typed_fields(stack):
    backend, port, guard = stack
    status, _, body = call(port, "POST", "/api/pipelines/validate", guard.token, body={"schema": "nope"})
    payload = json.loads(body)
    assert status in (400, 422) and payload["error"] and isinstance(payload["problems"], list)
    if backend == "asgi":
        assert payload["code"] and payload["retryable"] is False and len(payload["request_id"]) >= 8
        assert call(port, "GET", "/api/health", guard.token, headers={"X-Request-Id": "req-12345678"})[1]["x-request-id"] == "req-12345678"


def test_both_backends_return_identical_status_and_json_for_the_same_requests(tmp_path):
    results = {}
    for backend in ("legacy", "asgi"):
        server, guard = start(backend, tmp_path / backend)
        port = server.server_address[1]
        rows = []
        for method, path, body in (("GET", "/api/health", None), ("GET", "/api/operations", None), ("GET", "/api/datasets", None), ("GET", "/api/chat/status", None),
                                   ("GET", "/api/workspace/status", None), ("POST", "/api/workflows/plan", {"workflow": {}}), ("POST", "/api/tracking/ack", {}),
                                   ("GET", "/api/tracking/runs", None), ("GET", "/api/download?path=../etc/passwd", None), ("POST", "/api/pipelines/validate", {"x": 1})):
            status, _, raw = call(port, method, path, guard.token, body=body)
            data = json.loads(raw)
            rows.append((method, path, status, {k: v for k, v in data.items() if k not in ("code", "request_id", "retryable")} if isinstance(data, dict) else data))
        results[backend] = rows
        server.shutdown()
        server.server_close()
    assert results["legacy"] == results["asgi"]


def test_chunked_body_over_the_limit_is_rejected_without_content_length(tmp_path, monkeypatch):
    import atalla.runtime.asgi as asgi
    monkeypatch.setattr(asgi, "MAX_BODY", 1000)
    server, guard = start("asgi", tmp_path)
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.putrequest("POST", "/api/pipelines/validate")
    for k, v in (("Authorization", f"Bearer {guard.token}"), ("Content-Type", "application/json"), ("Transfer-Encoding", "chunked")):
        connection.putheader(k, v)
    connection.endheaders()
    for _ in range(5):
        connection.send(b"%x\r\n%s\r\n" % (400, b"a" * 400))
    connection.send(b"0\r\n\r\n")
    assert connection.getresponse().status == 413
    server.shutdown()
    server.server_close()


def test_binds_loopback_only_shuts_down_cleanly_and_never_imports_gpu_libraries(tmp_path):
    import sys
    server, guard = start("asgi", tmp_path)
    assert server.server_address[0] == "127.0.0.1" and server.server_address[1] > 0
    assert not {"torch", "cudf", "cupy", "vllm"} & set(sys.modules)
    port = server.server_address[1]
    server.shutdown()
    server.server_close()
    with pytest.raises(OSError):
        call(port, "GET", "/api/health", guard.token)


def test_health_is_not_blocked_by_a_slow_handler(tmp_path, monkeypatch):
    from atalla.runtime.api import Runtime
    gate = threading.Event()
    monkeypatch.setattr(Runtime, "get_datasets", lambda self, q: (gate.wait(5), [])[1])
    server, guard = start("asgi", tmp_path)
    port = server.server_address[1]
    slow = threading.Thread(target=call, args=(port, "GET", "/api/datasets", guard.token), daemon=True)
    slow.start()
    time.sleep(0.2)
    started = time.monotonic()
    assert call(port, "GET", "/api/health", guard.token)[0] == 200
    assert time.monotonic() - started < 1.0       # the event loop and other requests stay responsive
    gate.set()
    slow.join(5)
    server.shutdown()
    server.server_close()


def test_relay_worker_forwards_to_the_asgi_server(tmp_path):
    """The unchanged cloud worker (sealed frames, replay protection) talks to the ASGI backend."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    import test_cloud_worker as t
    from atalla.runtime import cloud_worker as cloud
    server, guard = start("asgi", tmp_path)
    relay, seal = t.MemoryRelay(), cloud.Seal(cloud.parse_code(t.code()))
    worker = cloud.Worker(relay, seal, server.server_address[1], guard.token)
    worker.accept("request-asgi01", seal.seal(t.ask(seal, "GET", "health"), "req", "request-asgi01")).join(10)
    status, body = relay.answer(seal, "request-asgi01")
    assert status == 200 and json.loads(body)["status"] == "ok"
    server.shutdown()
    server.server_close()


# -- chat streaming through both backends (MOCKED engine; proves the transport, not a model) -----------------------------------------
import sys  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from test_chat_transport import MODEL, SlowEngine, chat_body, events  # noqa: E402

from atalla.inference import FakeInferenceEngine  # noqa: E402


@pytest.mark.parametrize("backend", ["legacy", "asgi"])
def test_sse_stream_is_ordered_unbuffered_and_has_exactly_one_terminal_event(tmp_path, backend):
    server, guard = start(backend, tmp_path, chat_engine=FakeInferenceEngine())
    port = server.server_address[1]
    status, headers, raw = call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-sse00001"))
    assert status == 200 and {k.lower(): v for k, v in headers.items()}["content-type"].startswith("text/event-stream")
    ev = events(raw)
    assert [e for e, _ in ev][0] == "status" and [e for e, _ in ev].count("done") == 1 and [e for e, _ in ev][-1] == "done"
    assert [d["seq"] for _, d in ev] == list(range(len(ev))) and all(d["schema"] == "atalla.chat-event/1" for _, d in ev)
    assert "".join(d["text"] for e, d in ev if e == "delta") == "This is a mocked reply."
    assert call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-sse00001"))[0] == 409      # request id is single use
    assert call(port, "POST", "/api/chat/stream", guard.token, body={"request_id": "req-bad"})[0] == 422
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("backend", ["legacy", "asgi"])
def test_first_chunk_arrives_before_the_generation_ends_and_disconnect_cancels_and_frees_the_slot(tmp_path, backend):
    engine = SlowEngine()
    server, guard = start(backend, tmp_path, chat_engine=engine)
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request("POST", "/api/chat/stream", json.dumps(chat_body("req-sse00002")), {"Content-Type": "application/json", "Authorization": f"Bearer {guard.token}"})
    sock = connection.sock
    response = connection.getresponse()
    started = time.monotonic()
    first = response.readline() + response.readline()
    assert first.startswith(b"event: status") and time.monotonic() - started < 3        # generation is still running: the data was not buffered
    assert engine.first.wait(5)
    other = call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-sse00003"))
    assert other[0] in (409, 429, 503)                                                    # one generation at a time
    sock.shutdown(2)
    connection.close()                                                                    # the browser went away
    deadline = time.time() + 10
    while time.time() < deadline and "req-sse00002" not in engine.cancelled_ids:
        time.sleep(0.05)
    assert "req-sse00002" in engine.cancelled_ids
    engine.gate.set()
    while time.time() < deadline:
        status = call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-sse00004"))[0]
        if status == 200:
            break
        time.sleep(0.1)
    assert status == 200                                                                  # the slot is free again
    server.shutdown()
    server.server_close()


class BlockedStepEngine(FakeInferenceEngine):
    """MOCKED: one token, then a step that blocks until the engine is cancelled (a stuck token step). No timeout shortcut."""

    def __init__(self):
        super().__init__()
        self.first, self.unblocked, self.cancelled_ids, self.exited = threading.Event(), threading.Event(), [], threading.Event()

    def stream(self, request):
        from atalla.inference.protocol import ChatDelta
        try:
            yield ChatDelta(request_id=request.request_id, index=0, text="one ", provenance="MOCKED")
            self.first.set()
            self.unblocked.wait(60)          # only cancel() ends this step early
            yield ChatDelta(request_id=request.request_id, index=1, text="late ", provenance="MOCKED")
        finally:
            self.exited.set()

    def cancel(self, request_id):
        self.cancelled_ids.append(request_id)
        self.unblocked.set()
        super().cancel(request_id)


def test_disconnect_cancels_the_engine_even_while_a_token_step_is_blocked_and_frees_the_slot(tmp_path):
    engine = BlockedStepEngine()
    server, guard = start("asgi", tmp_path, chat_engine=engine)
    port = server.server_address[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request("POST", "/api/chat/stream", json.dumps(chat_body("req-blk00001")), {"Content-Type": "application/json", "Authorization": f"Bearer {guard.token}"})
    sock = connection.sock
    response = connection.getresponse()
    assert response.readline().startswith(b"event: status")
    assert engine.first.wait(5)
    time.sleep(0.3)                                                # the next token step is now blocked inside the engine
    started = time.monotonic()
    sock.shutdown(2)
    connection.close()                                             # the browser went away mid-step
    assert engine.exited.wait(5), "the blocked step was never cancelled"
    assert time.monotonic() - started < 5 and set(engine.cancelled_ids) == {"req-blk00001"}   # cancel is idempotent: the generator's own cleanup may repeat it
    deadline, status = time.time() + 10, 0
    while time.time() < deadline:
        status = call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-blk00002"))[0]
        if status == 200:
            break
        time.sleep(0.1)
    assert status == 200                                           # the slot was released by the generator's own close, not another request's
    server.shutdown()
    server.server_close()


def test_slow_chat_validation_does_not_block_health_or_other_requests(tmp_path):
    server, guard = start("asgi", tmp_path, chat_engine=FakeInferenceEngine())
    port = server.server_address[1]
    from atalla.inference.transport import ChatService
    real = ChatService.validate
    ChatService.validate = lambda self, body: (time.sleep(1.5), real(self, body))[1]
    try:
        slow = threading.Thread(target=lambda: call(port, "POST", "/api/chat/stream", guard.token, body=chat_body("req-slow0001")))
        slow.start()
        time.sleep(0.3)
        started = time.monotonic()
        assert call(port, "GET", "/api/health", guard.token)[0] == 200
        assert time.monotonic() - started < 1.0                      # the event loop stayed free while validation ran in a worker thread
        slow.join(10)
    finally:
        ChatService.validate = real
        server.shutdown()
        server.server_close()
