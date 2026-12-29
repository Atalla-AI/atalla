import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from atalla.exceptions import EngineUnavailableError, SecurityError
from atalla.inference import (ChatRequest, FakeInferenceEngine, InferenceConfig, ToolApproval,
                              VllmEngine, create_engine)
from atalla.inference import compat, models, structured, tools
from atalla.inference.engine import collect

REV = "a" * 40


def request(**kw):
    base = dict(request_id="req-00000001", workspace_id="ws1", model_id="Qwen/Qwen2.5-0.5B-Instruct",
                messages=[{"role": "user", "content": "hi"}])
    return ChatRequest(**{**base, **kw})


def test_import_loads_no_heavy_runtime(tmp_path):
    code = ("import sys, atalla.inference;"
            "print([m for m in ('torch','vllm','cupy','transformers','huggingface_hub') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={"PYTHONPATH": os.pathsep.join(sys.path), "PATH": ""})
    assert out.stdout.strip() == "[]", out.stderr


def test_config_rejects_unsafe_settings():
    ok = InferenceConfig(model_id="m", revision=REV)
    assert ok.trust_remote_code is False and ok.tensor_parallel_size == 1
    for bad in ({"revision": "main"}, {"trust_remote_code": True}, {"tensor_parallel_size": 2},
                {"dtype": "float8"}, {"gpu_memory_utilization": 0.9}, {"typo": 1}):
        with pytest.raises(ValidationError):
            InferenceConfig(**{"model_id": "m", "revision": REV, **bad})


def test_protocol_rejects_bad_requests():
    for bad in ({"request_id": "x"}, {"max_tokens": 0}, {"messages": []}, {"workspace_id": "../x"}, {"extra": 1}):
        with pytest.raises(ValidationError):
            request(**bad)


def test_fake_engine_is_labelled_mocked_and_streams():
    engine = FakeInferenceEngine()
    assert engine.health().provenance == "MOCKED"
    response = collect(engine, request())
    assert response.provenance == "MOCKED" and response.text == "This is a mocked reply."
    assert [d.index for d in engine.stream(request())] == [0, 1, 2, 3, 4]


def test_cancel_and_close():
    engine = FakeInferenceEngine()
    stream = engine.stream(request())
    next(stream)
    engine.cancel("req-00000001")
    assert list(stream) == []
    assert collect(engine, request()).finish_reason == "cancelled"
    engine.close()
    with pytest.raises(EngineUnavailableError):
        list(engine.stream(request()))


def test_max_tokens_bounds_output():
    assert len(list(FakeInferenceEngine().stream(request(max_tokens=2)))) == 2


def test_vllm_engine_refuses_without_gates():
    engine = VllmEngine(InferenceConfig(model_id="m", revision=REV))
    assert engine.health().state == "OFFLINE"
    with pytest.raises(EngineUnavailableError, match="UNKNOWN"):
        engine.load()
    with pytest.raises(EngineUnavailableError):
        list(engine.stream(request()))
    with pytest.raises(EngineUnavailableError):
        create_engine(None)


def test_compat_wrong_sm_is_a_problem():
    verdict = compat.check(sm=(7, 5), torch_cuda="13.0")
    assert not verdict["ok"] and any("SM 7.5" in p for p in verdict["problems"])


def test_model_allowlist_not_validated():
    assert "Qwen/Qwen2.5-0.5B-Instruct" in models.allowed_models()
    assert models.model_info("Qwen/Qwen2.5-0.5B-Instruct", REV).validated is False
    with pytest.raises(ValueError):
        models.model_info("evil/model", REV)


def test_tool_parsing_is_strict():
    good = structured.parse_tool_call('{"tool":"dataset_profile","arguments":{"dataset_id":"d1"}}')
    assert good.mutating is False and good.requires_confirmation
    assert structured.parse_tool_call(
        '{"tool":"pipeline_draft_save","arguments":{"pipeline_id":"p","spec":{}}}').mutating
    for bad in ("not json", '{"tool":"shell","arguments":{}}', '{"tool":"dataset_profile","arguments":{"x":1}}',
                '{"tool":"dataset_profile"}', '[]', "x" * 5000):
        with pytest.raises(ValueError):
            structured.parse_tool_call(bad)


def test_tools_need_approval_and_workspace_match():
    proposal = structured.parse_tool_call('{"tool":"dataset_profile","arguments":{"dataset_id":"d1"}}')
    with pytest.raises(SecurityError):
        tools.authorize(proposal, None, "ws1")
    approve = lambda **kw: ToolApproval(**{"proposal_id": proposal.proposal_id, "approved": True,
                                           "workspace_id": "ws1", **kw})
    assert tools.authorize(proposal, approve(), "ws1").name == "dataset_profile"
    for bad in (approve(approved=False), approve(workspace_id="ws2"), approve(proposal_id="other")):
        with pytest.raises(SecurityError):
            tools.authorize(proposal, bad, "ws1")


def test_protocol_rejects_unknown_and_tool_roles():
    for role in ("tool", "function", "developer", "", "User"):
        with pytest.raises(ValidationError):
            request(messages=[{"role": role, "content": "hi"}])


# --- Transformers reference engine (fake backend: CPU only, nothing about a real model or GPU) -------------------------------------------

PINNED = "7ae557604adf67be50417f59c2c2f167def9a775"


class FakeBackend:
    def __init__(self, pieces=("a ", "b ", "c ", "d ")):
        self.pieces, self.closed, self.seen = pieces, False, None

    def generate_stream(self, messages, max_tokens, temperature, should_stop):
        self.seen = (messages, max_tokens, temperature)
        for piece in self.pieces:
            if should_stop():
                return
            yield piece

    def close(self):
        self.closed = True


def hf_engine(backend=None, revision=PINNED, model="Qwen/Qwen2.5-0.5B-Instruct"):
    from atalla.inference.transformers_engine import TransformersEngine

    return TransformersEngine(InferenceConfig(model_id=model, revision=revision), backend or FakeBackend())


def test_transformers_engine_streams_and_never_claims_vllm_or_gpu_validation():
    engine = hf_engine()
    assert engine.health().state == "OFFLINE"
    engine.load()
    health = engine.health()
    assert health.backend == "transformers-reference" and health.provenance == "UNVERIFIED" and "not vLLM" in health.detail
    response = collect(engine, request())
    assert response.text == "a b c d " and response.provenance == "UNVERIFIED" and "vllm" not in health.backend.lower()


def test_transformers_engine_refuses_unlisted_models_and_unpinned_revisions():
    for engine in (hf_engine(model="evil/model"), hf_engine(revision="b" * 40)):
        with pytest.raises(EngineUnavailableError):
            engine.load()
    with pytest.raises(EngineUnavailableError):
        list(hf_engine().stream(request()))          # not loaded


def test_transformers_engine_cancel_stops_generation_and_one_at_a_time():
    engine = hf_engine(FakeBackend(tuple("x " * 50)))
    engine.load()
    stream = engine.stream(request(request_id="req-aaaaaaaa"))
    first = next(stream)
    with pytest.raises(EngineUnavailableError):
        next(engine.stream(request(request_id="req-bbbbbbbb")))       # second concurrent generation refused
    engine.cancel("req-aaaaaaaa")
    rest = list(stream)
    assert first.text and len(rest) <= 1 and engine.was_cancelled("req-aaaaaaaa")
    assert list(engine.stream(request(request_id="req-cccccccc")))     # the lock was released


def test_create_engine_selects_backend_without_importing_a_runtime():
    from atalla.inference.transformers_engine import TransformersEngine

    config = InferenceConfig(model_id="Qwen/Qwen2.5-0.5B-Instruct", revision=PINNED)
    assert isinstance(create_engine(config, backend="transformers-reference"), TransformersEngine)
    assert isinstance(create_engine(config), VllmEngine)
    with pytest.raises(EngineUnavailableError):
        create_engine(config, backend="other")


def test_transformers_import_loads_no_heavy_runtime():
    code = ("import sys, atalla.inference.transformers_engine;"
            "print([m for m in ('torch','vllm','cupy','transformers','huggingface_hub') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": os.pathsep.join(sys.path), "PATH": ""})
    assert out.stdout.strip() == "[]", out.stderr


def test_qwen35_27b_fp8_is_admitted_for_vllm_only():
    model = "Qwen/Qwen3.5-27B-FP8"
    assert model in models.allowed_models()
    assert len(models.pinned_revision(model)) == 40
    info = models.model_info(model, models.pinned_revision(model))
    assert info.license == "apache-2.0" and info.validated_backends == ("vllm",)   # 2026-12-29 evidence, see models.py
    assert models.engine_args(model) == {"language_model_only": True}
    assert models.chat_template_kwargs(model) == {"enable_thinking": False}
