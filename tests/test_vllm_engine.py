"""VllmEngine and VllmBackend, CPU only. Everything that stands in for vLLM here is a FAKE: results are MOCKED and say nothing about a real vLLM build."""
import asyncio
import sys
import threading
import types

import pytest

from atalla.exceptions import EngineUnavailableError
from atalla.inference import InferenceConfig, VllmEngine
from atalla.inference.protocol import ChatRequest

MODEL, PINNED = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"


def request(rid="req-0001", max_tokens=8, model=MODEL):
    return ChatRequest(request_id=rid, workspace_id="w", model_id=model, messages=[{"role": "user", "content": "hi"}], max_tokens=max_tokens)


class FakeBackend:
    def __init__(self, pieces=("a ", "b ", "c ")):
        self.pieces, self.closed, self.seen = pieces, False, None

    def generate_stream(self, messages, max_tokens, temperature, should_stop):
        self.seen = (messages, max_tokens, temperature)
        for p in self.pieces:
            if should_stop():
                return
            yield p

    def close(self):
        self.closed = True


def engine(backend=None, **cfg):
    return VllmEngine(InferenceConfig(model_id=cfg.pop("model_id", MODEL), revision=cfg.pop("revision", PINNED), **cfg), backend=backend)


def test_injected_backend_is_always_labelled_mocked_and_never_unverified_ready():
    e = engine(FakeBackend())
    assert e.health().state == "OFFLINE"
    e.load()
    h = e.health()
    assert h.state == "READY" and h.provenance == "MOCKED" and h.backend == "vllm" and "MOCKED" in h.detail
    deltas = list(e.stream(request()))
    assert [d.text for d in deltas] == ["a ", "b ", "c "] and {d.provenance for d in deltas} == {"MOCKED"}
    assert e._backend is not None and [d.index for d in deltas] == [0, 1, 2]


def test_real_path_refuses_without_platform_facts_before_importing_anything():
    e = engine()
    with pytest.raises(EngineUnavailableError, match="UNKNOWN"):
        e.load()
    assert e.health().state == "OFFLINE" and "vllm" not in sys.modules


def test_allowlist_and_pinned_revision_are_enforced_even_with_a_backend():
    with pytest.raises(EngineUnavailableError, match="allowlist"):
        engine(FakeBackend(), model_id="evil/model").load()
    with pytest.raises(EngineUnavailableError, match="pinned"):
        engine(FakeBackend(), revision="0" * 40).load()


def test_stream_requires_load_matching_model_and_one_generation_at_a_time():
    e = engine(FakeBackend(tuple("x" for _ in range(3))))
    with pytest.raises(EngineUnavailableError):
        list(e.stream(request()))
    e.load()
    with pytest.raises(EngineUnavailableError, match="differs"):
        list(e.stream(request(model="other/model")))
    first = e.stream(request("req-0001"))
    next(first)
    with pytest.raises(EngineUnavailableError, match="one generation"):
        list(e.stream(request("req-0002")))
    first.close()
    assert [d.text for d in e.stream(request("req-0003"))] == ["x", "x", "x"]


def test_cancel_stops_generation_and_close_releases_the_backend():
    backend = FakeBackend(tuple("t" for _ in range(50)))
    e = engine(backend)
    e.load()
    out = []
    for d in e.stream(request("req-cancel")):
        out.append(d.text)
        if len(out) == 2:
            e.cancel("req-cancel")
    assert len(out) == 2 and e.was_cancelled("req-cancel") and not e.was_cancelled("other")
    e.close()
    assert backend.closed and e.health().state == "OFFLINE"
    with pytest.raises(EngineUnavailableError):
        list(e.stream(request()))


def test_messages_and_sampling_arguments_reach_the_backend():
    backend = FakeBackend()
    e = engine(backend)
    e.load()
    list(e.stream(request(max_tokens=5)))
    assert backend.seen[0] == [{"role": "user", "content": "hi"}] and backend.seen[1] == 5


# --- VllmBackend glue against a FAKE vllm (MOCKED) --------------------------------------------------------------------------------------------

class Calls:
    args = None
    sampling = None
    aborted: list
    shutdown_called = False
    tokenizer_kwargs = None


def install_fake_vllm(monkeypatch, texts, delay=0.0, fail_after=None):
    calls = Calls()
    calls.aborted = []

    class Out:
        def __init__(self, text, finished):
            self.outputs, self.finished = [types.SimpleNamespace(text=text)], finished

    class AsyncEngineArgs:
        def __init__(self, **kw):
            calls.args = kw

    class SamplingParams:
        def __init__(self, **kw):
            calls.sampling = kw

    class RequestOutputKind:
        DELTA = "DELTA"

    class AsyncLLM:
        @classmethod
        def from_engine_args(cls, args):
            assert asyncio.get_running_loop()  # created on the private loop, as vLLM requires a running loop
            return cls()

        async def generate(self, prompt, params, request_id):
            calls.prompt = prompt
            for i, t in enumerate(texts):
                if request_id in calls.aborted:
                    return
                if fail_after is not None and i == fail_after:
                    raise RuntimeError("engine died")
                await asyncio.sleep(delay)
                yield Out(t, finished=i == len(texts) - 1)

        async def abort(self, request_id):
            calls.aborted.append(request_id)

        def shutdown(self, timeout=None):
            calls.shutdown_called = True

    class Tokenizer:
        @staticmethod
        def from_pretrained(name, **kw):
            calls.tokenizer_kwargs = {"name": name, **kw}
            return types.SimpleNamespace(apply_chat_template=lambda msgs, tokenize, add_generation_prompt: "|".join(m["content"] for m in msgs),
                                         encode=lambda text, add_special_tokens: text.split())   # one "token" per word

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    module("vllm")
    module("vllm.engine")
    module("vllm.engine.arg_utils", AsyncEngineArgs=AsyncEngineArgs)
    module("vllm.sampling_params", SamplingParams=SamplingParams, RequestOutputKind=RequestOutputKind)
    module("vllm.v1")
    module("vllm.v1.engine")
    module("vllm.v1.engine.async_llm", AsyncLLM=AsyncLLM)
    module("transformers", AutoTokenizer=Tokenizer)
    return calls


def backend(config=None):
    from atalla.inference.vllm_backend import VllmBackend

    return VllmBackend(config or InferenceConfig(model_id=MODEL, revision=PINNED))


def test_backend_passes_pinned_single_gpu_arguments_and_no_credential(monkeypatch):
    calls = install_fake_vllm(monkeypatch, ["x"])
    b = backend()
    try:
        assert calls.args == {"model": MODEL, "revision": PINNED, "dtype": "bfloat16", "max_model_len": 2048, "gpu_memory_utilization": 0.10,
                              "max_num_seqs": 1, "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "trust_remote_code": False, "enforce_eager": True, "attention_backend": "TRITON_ATTN"}
        assert calls.tokenizer_kwargs == {"name": MODEL, "revision": PINNED, "trust_remote_code": False, "token": False}
    finally:
        b.close()


def test_backend_streams_deltas_in_order_with_delta_output_kind(monkeypatch):
    calls = install_fake_vllm(monkeypatch, ["Hel", "lo", "!"])
    b = backend()
    try:
        out = list(b.generate_stream([{"role": "user", "content": "q"}], 16, 0.0, lambda: False))
        assert out == ["Hel", "lo", "!"] and calls.sampling == {"max_tokens": 16, "temperature": 0.0, "output_kind": "DELTA"}
        assert calls.prompt == {"prompt": "q"} and calls.aborted == []
    finally:
        b.close()


def test_backend_cancel_aborts_the_request(monkeypatch):
    calls = install_fake_vllm(monkeypatch, [str(i) for i in range(200)], delay=0.002)
    b = backend()
    try:
        seen, stop = [], threading.Event()
        for piece in b.generate_stream([{"role": "user", "content": "q"}], 200, 0.0, stop.is_set):
            seen.append(piece)
            if len(seen) == 3:
                stop.set()
        assert 3 <= len(seen) < 200 and len(calls.aborted) == 1
    finally:
        b.close()


def test_backend_early_close_by_the_consumer_aborts(monkeypatch):
    calls = install_fake_vllm(monkeypatch, [str(i) for i in range(500)], delay=0.002)
    b = backend()
    try:
        gen = b.generate_stream([{"role": "user", "content": "q"}], 500, 0.0, lambda: False)
        next(gen), next(gen)
        gen.close()
        assert len(calls.aborted) == 1
    finally:
        b.close()


def test_backend_engine_failure_is_raised_not_swallowed(monkeypatch):
    install_fake_vllm(monkeypatch, ["a", "b", "c"], fail_after=1)
    b = backend()
    try:
        got = []
        with pytest.raises(EngineUnavailableError, match="RuntimeError"):
            for piece in b.generate_stream([{"role": "user", "content": "q"}], 8, 0.0, lambda: False):
                got.append(piece)
        assert got == ["a"]
    finally:
        b.close()


def test_backend_close_shuts_down_stops_the_loop_and_refuses_reuse(monkeypatch):
    calls = install_fake_vllm(monkeypatch, ["a"])
    b = backend()
    thread = b._thread
    b.close()
    assert calls.shutdown_called and not thread.is_alive()
    with pytest.raises(EngineUnavailableError):
        list(b.generate_stream([], 1, 0.0, lambda: False))
    b.close()  # idempotent


def test_engine_loads_the_real_backend_class_only_when_every_gate_passes(monkeypatch):
    monkeypatch.setattr("atalla.inference.admission.check", lambda: [])  # vllm is a FAKE here; admission has its own tests
    monkeypatch.setattr("atalla.inference.models.validated_on", lambda m, b: False)   # a fake module is not evidence: no GPU_VALIDATED claim
    install_fake_vllm(monkeypatch, ["ok"])
    monkeypatch.setattr("atalla.inference.compat.check", lambda sm, cuda: {"ok": True, "problems": []})
    e = VllmEngine(InferenceConfig(model_id=MODEL, revision=PINNED), sm=(12, 0), torch_cuda="13.0")
    e.load()
    try:
        deltas = list(e.stream(request()))
        # a FAKE vllm module answered, but the engine cannot know that; MODEL here has no allowlist evidence, so the label stays UNVERIFIED
        assert [d.text for d in deltas] == ["ok"] and e.health().provenance == "UNVERIFIED" and "UNVERIFIED" in e.health().detail
    finally:
        e.close()


def test_missing_vllm_is_a_clear_refusal_not_a_crash(monkeypatch):
    monkeypatch.setattr("atalla.inference.admission.check", lambda: [])  # vllm is a FAKE here; admission has its own tests
    monkeypatch.setattr("atalla.inference.compat.check", lambda sm, cuda: {"ok": True, "problems": []})
    monkeypatch.setitem(sys.modules, "transformers", None)  # import raises ImportError
    e = VllmEngine(InferenceConfig(model_id=MODEL, revision=PINNED), sm=(12, 0), torch_cuda="13.0")
    with pytest.raises(EngineUnavailableError, match="required package is missing"):
        e.load()


def test_attention_backend_is_triton_only_and_passed_explicitly():
    from atalla.inference.config import InferenceConfig
    cfg = InferenceConfig(model_id="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775")
    assert cfg.attention_backend == "TRITON_ATTN"
    for other in ("FLASH_ATTN", "FLASHINFER", "FLASHMLA", "auto"):
        with pytest.raises(ValueError):
            InferenceConfig(model_id="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775", attention_backend=other)


# --- context budget, timeouts, shutdown (FAKE vllm: MOCKED) -----------------------------------------------------------------------------------

def test_context_budget_drops_oldest_turns_then_shortens_the_reply_and_refuses_an_oversized_message(monkeypatch):
    calls = install_fake_vllm(monkeypatch, ["ok"])
    b = backend(InferenceConfig(model_id=MODEL, revision=PINNED, max_model_len=128))
    words = lambda tag, n: " ".join([tag] * n)
    try:
        history = [{"role": "system", "content": words("s", 10)}, {"role": "user", "content": words("old", 60)},
                   {"role": "assistant", "content": words("reply", 60)}, {"role": "user", "content": words("new", 20)}]
        list(b.generate_stream(history, 64, 0.0, lambda: False))
        prompt = calls.prompt["prompt"]
        assert "old" not in prompt and "reply" not in prompt and prompt.startswith("s ") and "new" in prompt
        assert calls.sampling["max_tokens"] == 64
        list(b.generate_stream([{"role": "user", "content": words("w", 100)}], 64, 0.0, lambda: False))
        assert calls.sampling["max_tokens"] == 28
        with pytest.raises(EngineUnavailableError, match="context window is 128"):
            list(b.generate_stream([{"role": "user", "content": words("w", 200)}], 8, 0.0, lambda: False))
    finally:
        b.close()


def test_a_stalled_engine_times_out_and_the_request_is_aborted(monkeypatch):
    monkeypatch.setattr("atalla.inference.vllm_backend.ABORT_TIMEOUT_S", 0.5)   # this fake ignores abort while asleep
    calls = install_fake_vllm(monkeypatch, ["a", "b"], delay=30)
    b = backend(InferenceConfig(model_id=MODEL, revision=PINNED, request_timeout_s=0.3))
    try:
        with pytest.raises(EngineUnavailableError, match="request timeout"):
            list(b.generate_stream([{"role": "user", "content": "q"}], 8, 0.0, lambda: False))
        assert len(calls.aborted) == 1
    finally:
        b.close()


def test_cancel_takes_effect_while_the_engine_is_silent(monkeypatch):
    monkeypatch.setattr("atalla.inference.vllm_backend.ABORT_TIMEOUT_S", 0.5)   # this fake ignores abort while asleep
    calls = install_fake_vllm(monkeypatch, ["a"], delay=30)
    b = backend()
    try:
        stop = threading.Event()
        threading.Timer(0.2, stop.set).start()
        assert list(b.generate_stream([{"role": "user", "content": "q"}], 8, 0.0, stop.is_set)) == []
        assert len(calls.aborted) == 1
    finally:
        b.close()


def test_close_during_a_generation_stops_it_before_shutting_down(monkeypatch):
    calls = install_fake_vllm(monkeypatch, [str(i) for i in range(2000)], delay=0.002)
    monkeypatch.setattr("atalla.inference.admission.check", lambda: [])
    monkeypatch.setattr("atalla.inference.compat.check", lambda sm, cuda: {"ok": True, "problems": []})
    e = VllmEngine(InferenceConfig(model_id=MODEL, revision=PINNED), sm=(12, 0), torch_cuda="13.0")
    e.load()
    seen, started = [], threading.Event()

    def consume():
        for delta in e.stream(request(max_tokens=1024)):
            seen.append(delta.text)
            started.set()

    worker = threading.Thread(target=consume)
    worker.start()
    assert started.wait(10)
    e.close()
    worker.join(10)
    assert not worker.is_alive() and len(seen) < 2000 and calls.shutdown_called and e.health().state == "OFFLINE"


def _gated_engine(monkeypatch, model_id, revision, admitted=True):
    monkeypatch.setattr("atalla.inference.admission.check", lambda: [] if admitted else ["native module differs"])
    install_fake_vllm(monkeypatch, ["ok"])
    monkeypatch.setattr("atalla.inference.compat.check", lambda sm, cuda: {"ok": True, "problems": []})
    return VllmEngine(InferenceConfig(model_id=model_id, revision=revision), sm=(12, 0), torch_cuda="13.0")


def test_label_is_gpu_validated_only_with_allowlist_evidence_and_an_admitted_build(monkeypatch):
    from atalla.inference import models

    evidence = next(m for m in models.allowed_models() if models.validated_on(m, "vllm"))
    e = _gated_engine(monkeypatch, evidence, models.pinned_revision(evidence))
    assert e._label == "UNVERIFIED"                      # before load nothing has been admitted
    e.load()
    try:
        assert e._label == "GPU_VALIDATED"
    finally:
        e.close()


def test_candidate_model_stays_unverified_even_on_an_admitted_build(monkeypatch):
    from atalla.inference import models

    candidate = "Qwen/Qwen3.5-27B-FP8"
    assert models.validated_on(candidate, "vllm")      # admitted 2026-12-29; this test needs a model WITHOUT evidence, so the entry is stripped here
    monkeypatch.setitem(models._CANDIDATES, candidate, {**models._CANDIDATES[candidate], "validated_backends": ()})
    assert not models.validated_on(candidate, "vllm")
    e = _gated_engine(monkeypatch, candidate, models.pinned_revision(candidate))
    e.load()
    try:
        assert e._label == "UNVERIFIED" and e.health().provenance == "UNVERIFIED"
    finally:
        e.close()


def test_stream_token_count_is_the_backends_count_not_the_chunk_count():
    class Counting(FakeBackend):
        def generate_stream(self, messages, max_tokens, temperature, should_stop):
            yield from super().generate_stream(messages, max_tokens, temperature, should_stop)
            self.last_tokens = 17

    e = engine(Counting())
    e.load()
    list(e.stream(request()))
    assert e.token_count(request().request_id) == 17
    e2 = engine(FakeBackend())
    e2.load()
    list(e2.stream(request()))
    assert e2.token_count(request().request_id) is None   # a backend that cannot count says so
