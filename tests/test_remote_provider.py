"""Real HTTP over loopback sockets against a local stand-in server (the server is a MOCK of a serving host; the transport is real)."""
import http.server
import json
import threading

import pytest

from atalla.exceptions import EngineUnavailableError, SecurityError
from atalla.inference import ChatRequest, RemoteConfig, RemoteProvider
from atalla.inference.protocol import ChatMessage
from atalla.inference.remote import vet_address

SEEN = {}


class Quiet(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):  # clients close mid-stream on purpose (cancel, limits)
        pass


class Handler(http.server.BaseHTTPRequestHandler):
    mode = "ok"

    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        SEEN["body"] = json.loads(self.rfile.read(length))
        SEEN["auth"] = self.headers.get("Authorization")
        SEEN["path"] = self.path
        mode = Handler.mode
        if mode == "redirect":
            self.send_response(302); self.send_header("Location", "http://169.254.169.254/latest"); self.end_headers(); return
        if mode == "401":
            self.send_response(401); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "text/html" if mode == "html" else "application/x-ndjson")
        self.end_headers()
        if mode == "big":
            self.wfile.write(json.dumps({"text": "x" * 5000}).encode() + b"\n")
            return
        if mode == "malformed":
            self.wfile.write(b"not json\n"); return
        for i in range(10):
            self.wfile.write(json.dumps({"text": f"t{i} "}).encode() + b"\n"); self.wfile.flush()


@pytest.fixture()
def server():
    Handler.mode = "ok"; SEEN.clear()
    httpd = Quiet(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


def config(server, **extra):
    base = dict(enabled=True, endpoint=f"http://127.0.0.1:{server.server_address[1]}", allowed_hosts=("127.0.0.1",),
                allowed_model_ids=("Qwen/Qwen2.5-0.5B-Instruct",), allow_loopback=True, timeout_seconds=5)
    return RemoteConfig(**(base | extra))


def req(**extra):
    return ChatRequest(**({"request_id": "req-00000001", "workspace_id": "w1", "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                           "messages": [ChatMessage(role="user", content="hi")], "max_tokens": 5} | extra))


def test_default_is_disabled_not_configured_and_never_touches_the_network():
    provider = RemoteProvider()
    assert provider.status()["state"] == "NOT_CONFIGURED"
    assert provider.health().state == "OFFLINE" and "NOT_CONFIGURED" in provider.health().detail
    with pytest.raises(EngineUnavailableError, match="NOT_CONFIGURED"):
        list(provider.stream(req()))


@pytest.mark.parametrize("extra, match", [
    ({"endpoint": None}, "enabled needs"), ({"allowed_hosts": ()}, "enabled needs"),
    ({"endpoint": "https://user:pw@example.com", "allowed_hosts": ("example.com",)}, "credentials"),
    ({"endpoint": "https://example.com/path", "allowed_hosts": ("example.com",)}, "credentials, path"),
    ({"endpoint": "https://example.com?x=1", "allowed_hosts": ("example.com",)}, "query"),
    ({"endpoint": "https://example.com", "allowed_hosts": ("other.com",)}, "allowed_hosts"),
    ({"endpoint": "http://example.com", "allowed_hosts": ("example.com",), "allow_loopback": False}, "cleartext"),
    ({"api_key_env": "lowercase"}, "String should match"),
])
def test_invalid_configurations_are_refused(server, extra, match):
    with pytest.raises(ValueError, match=match):
        config(server, **extra)


def test_streams_deltas_over_real_http_labelled_unverified_and_sends_no_dataset_ids(server):
    provider = RemoteProvider(config(server))
    deltas = list(provider.stream(req(dataset_ids=["secret-dataset"])))
    assert [d.text for d in deltas] == ["t0 ", "t1 ", "t2 ", "t3 ", "t4 "]  # stops at max_tokens
    assert {d.provenance for d in deltas} == {"UNVERIFIED"}
    assert SEEN["path"] == "/v1/atalla/chat" and "dataset_ids" not in SEEN["body"] and SEEN["auth"] is None
    assert provider.status()["state"] == "CONFIGURED"


def test_a_model_not_on_the_list_is_refused_before_any_request(server):
    with pytest.raises(SecurityError, match="not served"):
        list(RemoteProvider(config(server)).stream(req(model_id="evil/model")))
    assert not SEEN


def test_credential_comes_from_the_named_variable_and_never_appears_in_errors(server, monkeypatch):
    provider = RemoteProvider(config(server, api_key_env="ATALLA_TEST_KEY"))
    monkeypatch.delenv("ATALLA_TEST_KEY", raising=False)
    with pytest.raises(EngineUnavailableError, match="AUTH_REQUIRED"):
        list(provider.stream(req()))
    monkeypatch.setenv("ATALLA_TEST_KEY", "s3cret-value")
    list(provider.stream(req(request_id="req-00000002")))
    assert SEEN["auth"] == "Bearer s3cret-value"
    assert "s3cret-value" not in repr(provider.config) and "s3cret-value" not in provider.config.model_dump_json()
    Handler.mode = "401"
    with pytest.raises(EngineUnavailableError) as error:
        list(provider.stream(req(request_id="req-00000003")))
    assert "s3cret-value" not in str(error.value) and "AUTH_REQUIRED" in str(error.value)


def test_redirects_are_not_followed(server):
    Handler.mode = "redirect"
    with pytest.raises(SecurityError, match="redirect"):
        list(RemoteProvider(config(server)).stream(req()))


@pytest.mark.parametrize("mode, error", [("html", EngineUnavailableError), ("malformed", EngineUnavailableError), ("big", SecurityError)])
def test_bad_responses_are_refused(server, mode, error):
    Handler.mode = mode
    with pytest.raises(error):
        list(RemoteProvider(config(server, max_response_bytes=1024)).stream(req()))


def test_oversized_requests_and_rate_limit(server):
    provider = RemoteProvider(config(server, max_request_bytes=1024, requests_per_minute=2))
    with pytest.raises(SecurityError, match="larger"):
        list(provider.stream(req(messages=[ChatMessage(role="user", content="x" * 5000)])))
    provider = RemoteProvider(config(server, requests_per_minute=2))
    for i in range(2):
        list(provider.stream(req(request_id=f"req-0000010{i}")))
    with pytest.raises(EngineUnavailableError, match="rate limit"):
        list(provider.stream(req(request_id="req-00000199")))


def test_cancel_stops_the_stream_and_close_refuses_new_requests(server):
    provider = RemoteProvider(config(server))
    got = []
    for delta in provider.stream(req(max_tokens=10)):
        got.append(delta.text)
        if len(got) == 2:
            provider.cancel("req-00000001")
    assert len(got) <= 3 and provider.was_cancelled("req-00000001")
    provider.close()
    with pytest.raises(EngineUnavailableError, match="closed"):
        list(provider.stream(req(request_id="req-00000009")))


def test_unreachable_host_is_a_clean_error():
    config_ = RemoteConfig(enabled=True, endpoint="http://127.0.0.1:9", allowed_hosts=("127.0.0.1",), allowed_model_ids=("Qwen/Qwen2.5-0.5B-Instruct",),
                           allow_loopback=True, timeout_seconds=2)
    with pytest.raises(EngineUnavailableError, match="cannot reach"):
        list(RemoteProvider(config_).stream(req()))


@pytest.mark.parametrize("address", ["10.0.0.5", "192.168.1.1", "172.16.0.9", "169.254.169.254", "127.0.0.1", "0.0.0.0", "::1", "fe80::1", "fc00::1", "::ffff:10.0.0.1", "224.0.0.1", "100.64.0.1"])
def test_non_public_addresses_are_refused(address):
    with pytest.raises(SecurityError):
        vet_address(address, allow_loopback=False)


def test_public_addresses_pass():
    assert str(vet_address("93.184.216.34", allow_loopback=False)) == "93.184.216.34"
