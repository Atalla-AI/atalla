"""molab bridge: transport safety, remote-agent validation, polled chat streaming/cancellation, report validation. CPU only, no network."""
import json
import os
import subprocess
import threading
from types import SimpleNamespace

import pytest

from atalla.engines import gpu_suite
from atalla.exceptions import EngineUnavailableError, SecurityError
from atalla.inference.protocol import ChatRequest
from atalla.runtime import molab_agent as agent, molab_bridge as B
from atalla.runtime.local_api import ChatHttpError, Runtime
from atalla.runtime.permissions import Guard
from atalla.runtime.workspace import Workspace

URL = "https://sb-0123456789abcdef.molab.run"
QWEN = "Qwen/Qwen3.5-4B"


def pairing(tmp_path, token_mode=0o600, url=URL):
    base = tmp_path / "pair"
    base.mkdir(mode=0o700)
    (base / "marimo.token").write_text("SECRET-TOKEN-VALUE-0123456789abcdef0123456789abcdef")
    (base / "marimo.token").chmod(token_mode)
    (base / "session.json").write_text(json.dumps({"url": url, "notebook": "nb-abcdef0123456789"}))
    return base


def fake_runner(answer, calls):
    def run(argv, **kwargs):
        calls.append(argv)
        script = open(argv[argv.index("--file") + 1]).read()
        calls[-1] = argv + [script]
        stdout = json.dumps({"success": True, "outcome": "succeeded", "stdout": "ATALLA_BRIDGE " + json.dumps({"ok": True, "protocol": 1, "result": answer}) + "\n"})
        return subprocess.CompletedProcess(argv, 0, stdout, "")
    return run


# -- transport ---------------------------------------------------------------------------------------------------------------------------------
def test_the_token_is_passed_by_file_name_never_on_the_command_line_or_in_the_script(tmp_path):
    calls = []
    transport = B.PairTransport(B.PairSession.load(tmp_path and pairing(tmp_path)), runner=fake_runner({"x": 1}, calls))
    assert transport.call("chat_status") == {"x": 1}
    argv, script = calls[0][:-1], calls[0][-1]
    assert "--token-file" in argv and "SECRET-TOKEN-VALUE" not in " ".join(argv) and "SECRET-TOKEN-VALUE" not in script
    assert argv[:3] == ["marimo", "pair", "execute"] and "shell" not in argv
    assert script.rstrip().endswith("main('chat_status', _json.loads('{}'))")


def test_unknown_actions_and_oversized_requests_never_leave_the_controller(tmp_path):
    transport = B.PairTransport(B.PairSession.load(pairing(tmp_path)), runner=fake_runner({}, []))
    with pytest.raises(B.BridgeError):
        transport.call("run_shell")
    with pytest.raises(B.BridgeError):
        transport.call("chat_send", {"request": {"request_id": "x" * 200_000}})


@pytest.mark.parametrize("url", ["http://sb-1.molab.run", "https://evil.example.com", "https://user:pw@sb-1.molab.run", "https://molab.run.evil.com"])
def test_only_https_molab_or_marimo_hosts_are_accepted(tmp_path, url):
    with pytest.raises(SecurityError):
        B.PairSession.load(pairing(tmp_path, url=url))


def test_a_world_readable_token_is_refused(tmp_path):
    with pytest.raises(B.BridgeError):
        B.PairSession.load(pairing(tmp_path, token_mode=0o644))


def test_errors_never_contain_urls_or_tokens(tmp_path):
    def failing(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, "", f"failed for {URL}/x token SECRET0123456789abcdefSECRET0123456789abcdef")
    transport = B.PairTransport(B.PairSession.load(pairing(tmp_path)), runner=failing)
    with pytest.raises(B.BridgeError) as error:
        transport.call("chat_status")
    assert "molab.run" not in str(error.value) and "SECRET0123" not in str(error.value)


# -- remote agent ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "ROOT", str(tmp_path / "bridge"))
    monkeypatch.setattr(agent, "CHAT_ROOT", str(tmp_path / "bridge" / "chat"))
    return tmp_path


def run_agent(action, params, capsys):
    agent.main(action, params)
    out = capsys.readouterr().out
    return json.loads(out[len(agent.__dict__.get("MARKER", "ATALLA_BRIDGE ")):])


@pytest.mark.parametrize("action,params", [
    ("shell", {}), ("job_start", {"kind": "shell", "rows": 5000}), ("job_start", {"kind": "analytics", "rows": True}),
    ("job_start", {"kind": "analytics", "rows": 10}), ("job_start", {"kind": "analytics", "rows": 5000, "seed": -1}),
    ("job_start", {"kind": "analytics", "rows": 5000, "config": {"sdk_src": "/etc/passwd"}}),
    ("job_start", {"kind": "analytics", "rows": 5000, "config": {"overlay": "/marimo/../etc"}}),
    ("chat_load", {"model_id": "a;rm -rf /", "revision": "0" * 40}), ("chat_load", {"model_id": QWEN, "revision": "main"}),
    ("chat_load", {"model_id": QWEN, "revision": "0" * 40, "dtype": "int4"}), ("chat_load", {"model_id": QWEN, "revision": "0" * 40, "gpu_memory_utilization": 0.9}),
    ("chat_poll", {"request_id": "../../etc/passwd", "cursor": 0}), ("chat_cancel", {"request_id": "x"}), ("job_status", {"job_id": "../x"}),
    ("chat_send", {"request": {"request_id": "../bad"}}),
])
def test_the_agent_refuses_hostile_or_malformed_requests(remote, capsys, action, params):
    answer = run_agent(action, params, capsys)
    assert answer["ok"] is False and ("refused" in answer or "error" in answer)


def test_poll_returns_complete_lines_only_and_resumes_from_the_cursor(remote, capsys):
    outbox = remote / "bridge" / "chat" / "outbox"
    outbox.mkdir(parents=True)
    (outbox / "req-12345678.jsonl").write_text('{"i":0,"t":"Hel"}\n{"i":1,"t":"lo"}\n{"i":2,"t":"par')
    first = run_agent("chat_poll", {"request_id": "req-12345678", "cursor": 0}, capsys)["result"]
    assert [e["t"] for e in first["events"]] == ["Hel", "lo"] and first["cursor"] == 2 and not first["done"]
    (outbox / "req-12345678.jsonl").write_text('{"i":0,"t":"Hel"}\n{"i":1,"t":"lo"}\n{"i":2,"t":"!"}\n{"done":true,"finish":"stop","tokens":3}\n')
    second = run_agent("chat_poll", {"request_id": "req-12345678", "cursor": 2}, capsys)["result"]
    assert [e.get("t") for e in second["events"]] == ["!", None] and second["done"]


def test_cancel_only_creates_a_flag_file_named_by_a_validated_id(remote, capsys):
    run_agent("chat_cancel", {"request_id": "req-12345678"}, capsys)
    assert (remote / "bridge" / "chat" / "cancel" / "req-12345678").exists()


def test_send_is_refused_while_the_worker_is_not_ready(remote, capsys):
    answer = run_agent("chat_send", {"request": {"request_id": "req-12345678", "messages": []}}, capsys)["result"]
    assert answer["accepted"] is False and answer["reason"] == "NOT_READY"


# -- chat engine over a fake bridge ------------------------------------------------------------------------------------------------------------
class FakeBridge:
    def __init__(self, polls):
        self.polls, self.sent, self.cancelled, self.config = list(polls), [], [], B.BridgeConfig()
        self.state = {"state": "READY", "revision": "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97", "model_id": QWEN, "dtype": "float16"}

    def _call(self, action, params=None, timeout=None):
        if action == "chat_status":
            return dict(self.state)
        if action == "chat_send":
            self.sent.append(params["request"])
            return {"accepted": True}
        if action == "chat_cancel":
            self.cancelled.append(params["request_id"])
            return {"cancel_requested": True}
        if action == "chat_poll":
            return self.polls.pop(0) if self.polls else {"events": [], "cursor": params["cursor"], "done": False, "worker_alive": True}
        raise AssertionError(action)


def request(text="hi"):
    return ChatRequest(request_id="req-abcdef0123", workspace_id="local", model_id=QWEN, messages=[{"role": "user", "content": text}], max_tokens=32)


def test_polled_streaming_yields_chunks_in_order_and_reports_the_finish(monkeypatch):
    polls = [{"events": [{"i": 0, "t": "Par"}], "cursor": 1, "done": False, "worker_alive": True},
             {"events": [{"i": 1, "t": "is"}, {"done": True, "finish": "stop", "tokens": 2}], "cursor": 3, "done": True, "worker_alive": True}]
    engine = B.PairChatEngine(FakeBridge(polls), QWEN, sleep=lambda s: None)
    deltas = list(engine.stream(request()))
    assert [d.text for d in deltas] == ["Par", "is"] and [d.index for d in deltas] == [0, 1]
    assert all(d.provenance == "UNVERIFIED" for d in deltas)       # a remote worker never claims GPU_VALIDATED
    assert engine.finish_reason("req-abcdef0123") == "stop" and not engine.was_cancelled("req-abcdef0123")
    assert engine.bridge.sent[0]["request_id"] == "req-abcdef0123"


def test_cancellation_signals_the_worker_and_ends_the_stream_as_cancelled():
    bridge = FakeBridge([{"events": [{"i": 0, "t": "one"}], "cursor": 1, "done": False, "worker_alive": True}])
    engine = B.PairChatEngine(bridge, QWEN, sleep=lambda s: None)
    out = []
    for delta in engine.stream(request()):
        out.append(delta.text)
        engine.cancel("req-abcdef0123")
    assert out == ["one"] and bridge.cancelled == ["req-abcdef0123"]
    assert engine.was_cancelled("req-abcdef0123") and engine.finish_reason("req-abcdef0123") == "cancelled"


def test_a_dead_worker_or_an_unready_model_is_an_error_not_silence():
    dead = B.PairChatEngine(FakeBridge([{"events": [], "cursor": 0, "done": False, "worker_alive": False}]), QWEN, sleep=lambda s: None)
    with pytest.raises(EngineUnavailableError):
        list(dead.stream(request()))
    bridge = FakeBridge([])
    bridge.state = {"state": "MODEL_LOADING"}
    with pytest.raises(EngineUnavailableError):
        list(B.PairChatEngine(bridge, QWEN, sleep=lambda s: None).stream(request()))


def test_health_reports_remote_state_and_a_revision_mismatch_is_an_error():
    bridge = FakeBridge([])
    engine = B.PairChatEngine(bridge, QWEN)
    assert engine.health().state == "READY" and engine.health().provenance == "UNVERIFIED"
    bridge.state["revision"] = "f" * 40
    engine._remote_at = 0
    assert engine.health().state == "ERROR"


def test_an_unlisted_model_is_refused():
    with pytest.raises(EngineUnavailableError):
        B.PairChatEngine(FakeBridge([]), "someone/else-7b")


# -- analytics reports -----------------------------------------------------------------------------------------------------------------------
def test_a_job_report_must_validate_and_belong_to_the_job(tmp_path, monkeypatch):
    from tests.test_gpu_suite import FakeWorker, patch
    worker = FakeWorker()
    patch(monkeypatch, worker)
    good = json.loads(gpu_suite.run_suite(worker, run_id="job0000000000001", sdk_version="t").model_dump_json(by_alias=True))
    bridge = B.MolabBridge(B.PairTransport(B.PairSession.load(pairing(tmp_path)), runner=fake_runner({}, [])))
    monkeypatch.setattr(bridge, "_call", lambda action, params=None, timeout=None: {"state": "done", "report": good})
    assert bridge.job("job0000000000001")["report"]["source"] == "LIVE_GPU_JOB"
    with pytest.raises(B.BridgeError):
        bridge.job("job0000000000002")                      # someone else's report
    good["source"] = "IMPORTED_NOTEBOOK_EVIDENCE"
    with pytest.raises(B.BridgeError):
        bridge.job("job0000000000001")                      # a job report must be a live one
    good["analytics"]["rows"] = 10**9
    with pytest.raises(ValueError):
        bridge.job("job0000000000001")                      # schema bounds


def test_job_parameters_are_bounded_in_the_controller_too(tmp_path):
    bridge = B.MolabBridge(B.PairTransport(B.PairSession.load(pairing(tmp_path)), runner=fake_runner({}, [])))
    for rows, seed in ((True, 1), (10, 1), (10**7, 1), (5000, -5), (5000, "x")):
        with pytest.raises(SecurityError):
            bridge.start_job(rows, seed)


# -- runtime routes -----------------------------------------------------------------------------------------------------------------------------
def test_runtime_health_has_a_protocol_and_gpu_routes_say_so_when_nothing_is_configured(tmp_path):
    runtime = Runtime(Workspace(tmp_path))
    health = runtime.get_health({})
    assert health["protocol"] == 1 and health["gpu_bridge"] is False
    assert runtime.get_gpu_status({}) == {"configured": False, "online": False}
    for call, arg in ((runtime.post_gpu_jobs, {"kind": "analytics", "rows": 5000}), (runtime.get_gpu_jobs, {"id": "x"}), (runtime.post_gpu_model_load, {})):
        with pytest.raises(ChatHttpError) as error:
            call(arg)
        assert error.value.status == 503


def test_job_requests_accept_only_the_documented_fields(tmp_path):
    runtime = Runtime(Workspace(tmp_path), bridge=SimpleNamespace(start_job=lambda rows, seed: {"accepted": True}))
    with pytest.raises(ChatHttpError):
        runtime.post_gpu_jobs({"kind": "analytics", "rows": 5000, "command": "rm -rf /"})
    with pytest.raises(ChatHttpError):
        runtime.post_gpu_jobs({"kind": "shell"})
    assert runtime.post_gpu_jobs({"kind": "analytics", "rows": 5000})["accepted"]


def test_session_rotation_invalidates_the_old_token_and_prints_the_new_one_only_to_the_operator(tmp_path):
    runtime, guard, printed = Runtime(Workspace(tmp_path)), Guard(8765), []
    runtime.guard, guard.on_rotate = guard, printed.append
    old = guard.token
    assert runtime.post_session_rotate({}) == {"rotated": True}
    assert not guard.check_token(f"Bearer {old}") and guard.check_token(f"Bearer {printed[0]}")


def test_a_remote_proposal_is_revalidated_locally_and_hostile_ones_are_dropped():
    good = {"proposals": [{"tool": "dataset_profile", "arguments": {"dataset_id": "sales"}}]}
    polls = [{"events": [{"i": 0, "t": "ok"}, good, {"done": True, "finish": "stop"}], "cursor": 3, "done": True, "worker_alive": True}]
    engine = B.PairChatEngine(FakeBridge(polls), QWEN, sleep=lambda s: None)
    req = request().model_copy(update={"dataset_ids": ["sales"]})
    list(engine.stream(req))
    made = engine.propose(req)
    assert [p.tool for p in made] == ["dataset_profile"] and made[0].requires_confirmation is True and made[0].arguments == {"dataset_id": "sales"}
    for bad in ({"tool": "dataset_profile", "arguments": {"dataset_id": "other"}},       # a dataset the request did not opt into
                {"tool": "os_system", "arguments": {"cmd": "id"}},                        # not a registered tool
                {"tool": "dataset_profile", "arguments": {"dataset_id": "sales", "x": 1}}):  # extra argument
        engine2 = B.PairChatEngine(FakeBridge([{"events": [{"proposals": [bad]}, {"done": True, "finish": "stop"}], "cursor": 2, "done": True, "worker_alive": True}]), QWEN, sleep=lambda s: None)
        list(engine2.stream(req))
        assert engine2.propose(req) == []
