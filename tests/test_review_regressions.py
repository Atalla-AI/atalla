"""Regressions for review findings: cancellation of a proposal, a failing generation thread, the remote adapter and native masks."""
import pytest

from atalla.exceptions import EngineUnavailableError, ExecutionError, SecurityError
from atalla.inference import remote
from atalla.inference.protocol import ChatMessage, ChatRequest
from test_vllm_engine import MODEL, engine


def request(model="Qwen/Qwen2.5-0.5B-Instruct", **extra):
    return ChatRequest(request_id="req-0001", workspace_id="w", model_id=model, messages=[ChatMessage(role="user", content="profile it")], **extra)


def test_a_cancelled_request_never_starts_a_tool_proposal():
    class Backend:
        def generate_json(self, *args):
            raise AssertionError("generation must not start for a cancelled request")

    cfg = engine(Backend())
    cfg.load()
    cfg.cancel("req-0001")
    assert cfg.propose(request(MODEL, dataset_ids=["ds_1"])) == []


def provider(endpoint, **extra):
    host = endpoint.split("//")[1].split(":")[0]
    return remote.RemoteProvider(remote.RemoteConfig(enabled=True, endpoint=endpoint, allowed_hosts=(host,),
                                                     allowed_model_ids=("Qwen/Qwen2.5-0.5B-Instruct",), **extra))


def test_cleartext_http_is_refused_for_a_public_address(monkeypatch):
    monkeypatch.setattr(remote.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 80))])
    with pytest.raises(SecurityError, match="loopback"):
        provider("http://example.com", allow_loopback=True)._connect()


def test_an_unsendable_credential_is_not_echoed(monkeypatch):
    import http.client

    monkeypatch.setenv("REMOTE_KEY", "sensitive-value\n")
    adapter = provider("http://127.0.0.1:1", allow_loopback=True, api_key_env="REMOTE_KEY")

    def connect():
        connection = http.client.HTTPConnection("127.0.0.1", 1)
        connection.sock = type("Sock", (), {"sendall": lambda self, b: None, "close": lambda self: None})()
        return connection

    monkeypatch.setattr(adapter, "_connect", connect)
    with pytest.raises(EngineUnavailableError) as caught:
        list(adapter.stream(request()))
    assert "sensitive-value" not in str(caught.value) and caught.value.__cause__ is None


def test_numeric_scan_refuses_a_short_validity_mask():
    np = pytest.importorskip("numpy")
    from atalla.native import ops

    column = ops.ColumnData(np.zeros(64), np.ones(1, dtype=bool))
    with pytest.raises(ExecutionError, match="same length"):
        ops.numeric_scan(None, column, 0.0, 1.0, None)
