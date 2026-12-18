"""Dataset context and tool proposals with a real-shaped engine. CPU only; the backend is a FAKE, so nothing here says anything about vLLM."""
import json
import os
import sys
import types

import pytest

from atalla.inference import InferenceConfig, VllmEngine
from atalla.inference.protocol import ChatRequest
from atalla.inference.structured import parse_proposal, proposal_schema
from atalla.inference.transport import ChatError, ChatService

MODEL, PINNED = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"


class Backend:
    def __init__(self, reply):
        self.reply, self.streamed, self.asked = reply, None, None

    def generate_stream(self, messages, max_tokens, temperature, should_stop):
        self.streamed = messages
        yield "ok"

    def generate_json(self, messages, schema, max_tokens, should_stop=lambda: False):
        self.asked = (messages, schema)
        return self.reply

    def close(self):
        pass


def service(reply, provider=None):
    backend = Backend(reply)
    engine = VllmEngine(InferenceConfig(model_id=MODEL, revision=PINNED), backend=backend)
    engine.load()
    return ChatService(engine, "default", provider), backend


def events(chat, rid="req-0001", datasets=("sales",)):
    request = chat.validate({"request_id": rid, "workspace_id": "default", "model_id": MODEL,
                             "messages": [{"role": "user", "content": "profile it"}], "dataset_ids": list(datasets)})
    chat.acquire()
    out = []
    for chunk in chat.stream(request):
        head, data = chunk.decode().strip().split("\n", 1)
        out.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_context_is_prepended_and_a_guided_proposal_is_only_a_proposal():
    chat, backend = service(json.dumps({"tool": "dataset_profile", "arguments": {"dataset_id": "sales"}}), lambda ids: "columns of " + ids[0])
    got = events(chat)
    assert backend.streamed[0] == {"role": "system", "content": "columns of sales"} and backend.streamed[1]["content"] == "profile it"
    proposal = [d["proposal"] for e, d in got if e == "proposal"][0]
    assert proposal["tool"] == "dataset_profile" and proposal["requires_confirmation"]
    decision = chat.approve({"proposal_id": proposal["proposal_id"], "approved": True, "workspace_id": "default"})
    assert decision["decision"] == "APPROVED" and decision["executed"] is False


@pytest.mark.parametrize("reply", ['{"tool": "none", "arguments": {}}', "not json", '{"tool": "shell", "arguments": {}}'])
def test_none_or_unusable_output_gives_no_proposal(reply):
    chat, _ = service(reply)
    assert [e for e, _ in events(chat)] == ["status", "delta", "done"]


def test_no_datasets_means_no_extra_generation_and_unknown_dataset_is_refused_without_burning_the_id():
    def provider(ids):
        if ids != ["sales"]:
            raise ValueError("unknown dataset")
        return "meta"

    chat, backend = service("{}", provider)
    events(chat, datasets=())
    assert backend.asked is None and len(backend.streamed) == 1
    with pytest.raises(ChatError) as refused:
        events(chat, "req-0002", ("nope",))
    assert refused.value.status == 422
    assert events(chat, "req-0002")[-1][0] == "done"


def test_schema_limits_datasets_and_tools():
    text = json.dumps(proposal_schema(["a"]))
    assert '"enum": ["a"]' in text and '"const": "none"' in text and "shell" not in text
    assert parse_proposal('{"tool": "quality_suggest", "arguments": {"dataset_id": "a"}}')[0].tool == "quality_suggest"


def test_backend_disables_the_flashinfer_sampler_before_importing_vllm(monkeypatch):
    from atalla.inference.vllm_backend import VllmBackend

    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    monkeypatch.setenv("VLLM_TRITON_ATTN_USE_TD", "1")
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))  # import stops right after the switch
    with pytest.raises(ImportError):
        VllmBackend(InferenceConfig(model_id=MODEL, revision=PINNED))
    assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0" and os.environ["VLLM_TRITON_ATTN_USE_TD"] == "0"


@pytest.mark.parametrize("reply", [
    '{"tool": "dataset_profile", "arguments": {"dataset_id": "payroll"}}',          # a dataset the request did not opt into
    '{"tool": "dataset_profile", "arguments": {"dataset_id": ["sales"]}}',
    '{"tool": "dataset_profile", "arguments": {}}',
    '{"tool": "pipeline_draft_save", "arguments": {"pipeline_id": "../x", "spec": "s"}}',
])
def test_arguments_outside_the_request_permissions_give_no_proposal(reply):
    chat, _ = service(reply)
    assert [e for e, _ in events(chat)] == ["status", "delta", "done"]


def test_approval_is_rejected_when_the_dataset_is_gone():
    present = {"sales"}

    def provider(ids):
        if not set(ids) <= present:
            raise ValueError("unknown dataset")
        return "meta"

    chat, _ = service(json.dumps({"tool": "dataset_profile", "arguments": {"dataset_id": "sales"}}), provider)
    proposal = [d["proposal"] for e, d in events(chat) if e == "proposal"][0]
    present.clear()
    decision = chat.approve({"proposal_id": proposal["proposal_id"], "approved": True, "workspace_id": "default"})
    assert decision["decision"] == "REJECTED" and decision["executed"] is False
