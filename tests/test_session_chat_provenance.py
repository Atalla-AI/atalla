"""SessionChatEngine must report what the model worker reports, not constants (2026-12-23 repair)."""
import pytest

from atalla.exceptions import EngineUnavailableError
from atalla.inference.protocol import ChatRequest
from atalla.session.chat import SessionChatEngine


class _Model:
    def cancel(self, _rid):
        pass


class FakeSession:
    def __init__(self, provenance, tokens, fail=False):
        self.provenance, self.tokens, self.fail, self.model = provenance, tokens, fail, _Model()

    def status(self):
        return {"session_id": "s1", "model": {"model_id": "Qwen/Qwen3.5-27B-FP8", "provenance": self.provenance, "pid": 1}, "objects": []}

    def _request(self, op, args, timeout=0, on_event=None):
        if op == "objects":
            return []
        assert op == "generate"
        if self.fail:
            raise RuntimeError("worker died")
        for piece in ("a", "b", "c"):
            on_event({"text": piece})
        return {"finish_reason": "stop", "tokens": self.tokens, "chunks": 3}


def req():
    return ChatRequest(request_id="req-prov-0001", workspace_id="w", model_id="Qwen/Qwen3.5-27B-FP8", messages=[{"role": "user", "content": "hi"}], max_tokens=8)


@pytest.mark.parametrize("label", ["UNVERIFIED", "GPU_VALIDATED"])
def test_deltas_carry_the_workers_own_provenance(label):
    e = SessionChatEngine(FakeSession(label, 41))
    deltas = list(e.stream(req()))
    assert {d.provenance for d in deltas} == {label} and len(deltas) == 3
    assert e.token_count("req-prov-0001") == 41           # the worker's count, not the 3 chunks
    assert e.finish_reason("req-prov-0001") == "stop"


def test_unknown_label_from_a_worker_is_not_trusted():
    assert {d.provenance for d in SessionChatEngine(FakeSession("VERIFIED_FOR_SURE", 1)).stream(req())} == {"UNVERIFIED"}


def test_no_count_when_the_worker_gives_none_and_failures_are_errors_not_completions():
    e = SessionChatEngine(FakeSession("UNVERIFIED", None))
    list(e.stream(req()))
    assert e.token_count("req-prov-0001") is None
    bad = SessionChatEngine(FakeSession("UNVERIFIED", 1, fail=True))
    with pytest.raises(EngineUnavailableError):
        list(bad.stream(req()))
    assert bad.finish_reason("req-prov-0001") is None      # never reported as finished
