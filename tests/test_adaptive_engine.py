"""The relay may start before the persistent session, or outlive it; its chat engine follows the session instead of being fixed at startup."""
import threading

import pytest

from atalla.inference.protocol import ChatDelta, ChatRequest, RuntimeHealth
from atalla.inference.transport import ChatService
from atalla.session.chat import AdaptiveEngine


class FakeSession:
    def __init__(self):
        self.up = False
        self.calls = 0

    def alive(self):
        self.calls += 1
        return self.up

    def status(self):
        return {"session_id": "ses-new", "model": {"model_id": "Qwen/Qwen3.5-27B-FP8", "provenance": "UNVERIFIED"}}


class Fallback:
    """The pair engine with no remote model: honestly OFFLINE."""
    def __init__(self):
        self.cancelled = []

    def health(self):
        return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail="no remote model")

    def stream(self, request):
        raise RuntimeError("offline")

    def cancel(self, request_id):
        self.cancelled.append(request_id)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def build(ttl=3.0):
    session, fallback, clock = FakeSession(), Fallback(), Clock()
    engine = AdaptiveEngine(session, fallback, ttl=ttl, clock=clock)
    # the session engine's health needs only status(); replace its stream/cancel with recorders
    engine._session_engine.cancel = lambda rid: engine._session_engine.__dict__.setdefault("cancelled", []).append(rid)
    return session, fallback, clock, engine


def test_relay_started_before_the_session_is_offline_then_follows_it():
    session, _, clock, engine = build()
    assert engine.health().state == "OFFLINE" and engine.active == "fallback"
    session.up = True
    assert engine.health().state == "OFFLINE"            # within the ttl the previous answer stands (no per-request probe storm)
    clock.t += 3.5
    health = engine.health()
    assert (health.state, health.model_id, health.session_id) == ("READY", "Qwen/Qwen3.5-27B-FP8", "ses-new") and engine.active == "session"


def test_a_session_that_disappears_is_noticed_and_nothing_is_substituted():
    session, _, clock, engine = build()
    session.up = True
    assert engine.health().state == "READY"
    session.up = False; clock.t += 3.5
    h = engine.health()
    assert h.state == "OFFLINE" and h.model_id is None   # no model name is invented for the fallback


def test_status_probe_is_cached_within_the_ttl():
    session, _, clock, engine = build()
    for _ in range(5):
        engine.health()
    assert session.calls == 1
    clock.t += 4; engine.health()
    assert session.calls == 2


def test_cancel_goes_to_the_engine_the_request_started_on():
    session, fallback, clock, engine = build()
    session.up = True
    started = threading.Event(); release = threading.Event()

    def slow_stream(request):
        started.set(); release.wait(5)
        yield ChatDelta(request_id=request.request_id, index=0, text="x", provenance="UNVERIFIED")
    engine._session_engine.stream = slow_stream
    request = ChatRequest(request_id="req-adapt-0001", workspace_id="default", model_id="Qwen/Qwen3.5-27B-FP8", messages=[{"role": "user", "content": "hi"}])
    out = []
    t = threading.Thread(target=lambda: out.extend(engine.stream(request))); t.start(); started.wait(5)
    session.up = False; clock.t += 10                 # the session vanishes while the request is in flight
    engine.health()
    engine.cancel("req-adapt-0001")
    assert engine._session_engine.__dict__.get("cancelled") == ["req-adapt-0001"] and fallback.cancelled == []
    release.set(); t.join(5)
    assert len(out) == 1


def test_chat_status_through_the_service_reports_the_served_model_only_when_the_session_is_up():
    session, _, clock, engine = build()
    service = ChatService(engine, "default")
    assert service.status()["served_model"] is None and service.status()["chat"]["ready"] is False
    session.up = True; clock.t += 5
    status = service.status()
    assert status["served_model"]["model_id"] == "Qwen/Qwen3.5-27B-FP8" and status["chat"] == {"ready": True, "reason": None}
    with pytest.raises(Exception) as other:
        service.validate({"request_id": "req-adapt-0002", "workspace_id": "default", "model_id": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "hi"}]})
    assert getattr(other.value, "status", None) == 409


def test_token_count_is_delegated_to_the_engine_that_served_the_request():
    _, fallback, _, engine = build()
    engine._session_engine._tokens["req-adapt-0009"] = 17
    assert engine.token_count("req-adapt-0009") == 17 and engine.token_count("req-unknown-0000") is None


def test_briefing_is_built_once_per_ttl_and_shared_by_concurrent_requests():
    import time as _t
    from atalla.session import chat as chatmod
    calls = []

    class S(FakeSession):
        def _request(self, name, params, timeout=0):
            calls.append(name); _t.sleep(0.05); return {"objects": []}
    session = S(); session.up = True
    engine = chatmod.SessionChatEngine(session)
    orig = chatmod.briefing; chatmod.briefing = lambda status, objects, model: "facts"
    try:
        status = session.status()
        threads = [threading.Thread(target=engine._facts, args=(status, "m")) for _ in range(8)]
        [t.start() for t in threads]; [t.join() for t in threads]
        assert calls.count("objects") == 1
        engine._facts_cache = (*engine._facts_cache[:2], 0.0, "stale")        # expired
        engine._facts(status, "m"); assert calls.count("objects") == 2
        engine._facts(status, "other"); assert calls.count("objects") == 3     # a different model never reuses it
    finally:
        chatmod.briefing = orig
