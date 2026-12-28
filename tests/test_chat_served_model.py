"""The model a session serves is reported by the engine as structured data; the allowlist is policy, not what is loaded."""
import pytest

from atalla.inference.engine import FakeInferenceEngine
from atalla.inference.protocol import RuntimeHealth
from atalla.inference.transport import ChatError, ChatService

QWEN = "Qwen/Qwen3.5-27B-FP8"


class Serving(FakeInferenceEngine):
    def __init__(self, model_id=QWEN, state="READY"):
        super().__init__()
        self.model_id, self.state = model_id, state

    def health(self):
        if self.state != "READY":
            return RuntimeHealth(state=self.state, provenance="UNVERIFIED", detail="no model")
        return RuntimeHealth(state="READY", provenance="UNVERIFIED", backend="vllm", detail=f"{self.model_id} in persistent session ses-1",
                             model_id=self.model_id, revision="abc", session_id="ses-1")


def body(model):
    return {"request_id": "req-served-1", "workspace_id": "default", "model_id": model, "messages": [{"role": "user", "content": "hi"}]}


def test_status_names_the_served_model_structurally():
    status = ChatService(Serving()).status()
    assert status["served_model"]["model_id"] == QWEN and status["served_model"]["session_id"] == "ses-1"
    assert status["served_model"]["on_allowlist"] is True
    assert status["chat"] == {"ready": True, "reason": None}
    assert status["detail"].startswith(QWEN) and status["models"]            # legacy fields stay


def test_offline_has_no_served_model_and_a_reason():
    status = ChatService(Serving(state="OFFLINE")).status()
    assert status["served_model"] is None and status["chat"] == {"ready": False, "reason": "offline"}
    assert ChatService(None).status()["chat"]["ready"] is False


def test_a_served_model_outside_the_allowlist_is_reported_not_chatable():
    status = ChatService(Serving("Qwen/Not-Listed")).status()
    assert status["served_model"]["on_allowlist"] is False
    assert status["chat"] == {"ready": False, "reason": "served_model_not_on_allowlist"}


def test_a_request_for_another_allowed_model_is_refused_without_loading():
    service = ChatService(Serving())
    with pytest.raises(ChatError) as error:
        service.validate(body("Qwen/Qwen3.5-4B"))
    assert error.value.status == 409
    assert service.validate(body(QWEN)).model_id == QWEN


def test_the_mock_engine_still_works_and_is_not_labelled_a_served_model():
    status = ChatService(FakeInferenceEngine()).status()
    assert status["served_model"] is None and status["chat"]["ready"] is True and status["provenance"] == "MOCKED"


def test_a_stream_closed_before_its_first_frame_frees_the_slot_once():
    service = ChatService(FakeInferenceEngine())
    request = service.validate({"request_id": "req-slot-001", "workspace_id": "default", "model_id": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "hi"}]})
    service.acquire(request.request_id)
    frames = service.stream(request)
    with pytest.raises(ChatError) as busy:
        service.acquire("req-other-001")
    assert busy.value.status == 429
    frames.close(); frames.close()                       # never iterated, closed twice
    service.acquire("req-other-002")                     # the slot is free again, and was released only once
    with pytest.raises(ChatError):
        service.acquire("req-other-003")


def test_a_finished_stream_does_not_release_twice():
    service = ChatService(FakeInferenceEngine())
    request = service.validate({"request_id": "req-slot-002", "workspace_id": "default", "model_id": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "hi"}]})
    service.acquire(request.request_id)
    frames = service.stream(request)
    list(frames); frames.close()
    service.acquire("req-next-0001")
    with pytest.raises(ChatError):
        service.acquire("req-next-0002")
