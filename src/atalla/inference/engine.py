"""Engines. ``FakeInferenceEngine`` is deterministic and labelled MOCKED; it can never report READY
as a real backend. ``VllmEngine`` imports vLLM only inside ``load`` and refuses when gates fail."""

import threading
from collections.abc import Iterator
from typing import Protocol

from ..exceptions import EngineUnavailableError
from . import compat
from .config import InferenceConfig
from .protocol import ChatDelta, ChatRequest, ChatResponse, RuntimeHealth


class Engine(Protocol):
    def health(self) -> RuntimeHealth: ...
    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]: ...
    def cancel(self, request_id: str) -> None: ...
    def close(self) -> None: ...


def collect(engine: Engine, request: ChatRequest) -> ChatResponse:
    parts, provenance, reason = [], "UNVERIFIED", "stop"
    for delta in engine.stream(request):
        parts.append(delta.text)
        provenance = delta.provenance
    text = "".join(parts)
    if getattr(engine, "was_cancelled", lambda _r: False)(request.request_id):
        reason = "cancelled"
    elif len(parts) >= request.max_tokens:
        reason = "length"
    return ChatResponse(request_id=request.request_id, model_id=request.model_id, text=text,
                        finish_reason=reason, provenance=provenance)


class FakeInferenceEngine:
    """MOCKED: echoes a fixed token sequence. For CPU tests and UI fixtures only."""

    def __init__(self, tokens: tuple[str, ...] = ("This ", "is ", "a ", "mocked ", "reply.")):
        self.tokens = tokens
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        self.closed = False

    def health(self) -> RuntimeHealth:
        # Deliberately never READY-with-GPU: a mock must not look like a backend.
        return RuntimeHealth(state="READY", provenance="MOCKED", backend="fake", detail="MOCKED engine")

    def was_cancelled(self, request_id: str) -> bool:
        return request_id in self._cancelled

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if self.closed:
            raise EngineUnavailableError("engine is closed")
        for i, token in enumerate(self.tokens[: request.max_tokens]):
            with self._lock:
                if request.request_id in self._cancelled:
                    break
            yield ChatDelta(request_id=request.request_id, index=i, text=token, provenance="MOCKED")

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled.add(request_id)

    def close(self) -> None:
        self.closed = True


class VllmEngine:
    """Real backend. Not validated: refuses to load unless every compat gate passes."""

    def __init__(self, config: InferenceConfig, sm: tuple[int, int] | None = None,
                 torch_cuda: str | None = None):
        self.config, self.sm, self.torch_cuda = config, sm, torch_cuda
        self._llm = None

    def health(self) -> RuntimeHealth:
        if self._llm is None:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail="model not loaded")
        return RuntimeHealth(state="READY", provenance="UNVERIFIED", backend="vllm")

    def load(self):
        verdict = compat.check(self.sm, self.torch_cuda)
        if not verdict["ok"]:
            raise EngineUnavailableError("inference refused: " + "; ".join(verdict["problems"]))
        from vllm import LLM  # lazy: the only place a heavy runtime is imported

        c = self.config
        self._llm = LLM(model=c.model_id, revision=c.revision, dtype=c.dtype,
                        max_model_len=c.max_model_len, gpu_memory_utilization=c.gpu_memory_utilization,
                        max_num_seqs=c.max_num_seqs, trust_remote_code=False, enforce_eager=c.enforce_eager)

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if self._llm is None:
            raise EngineUnavailableError("model not loaded")
        raise EngineUnavailableError("streaming not implemented until live evidence exists")

    def cancel(self, request_id: str) -> None:
        raise EngineUnavailableError("cancellation not implemented until live evidence exists")

    def close(self) -> None:
        self._llm = None


def create_engine(config: InferenceConfig | None = None, mock: bool = False, backend: str = "vllm") -> Engine:
    """`backend="transformers-reference"` selects the Transformers reference engine (never a vLLM label)."""
    if mock:
        return FakeInferenceEngine()
    if config is None:
        raise EngineUnavailableError("a real engine needs an InferenceConfig")
    if backend == "transformers-reference":
        from .transformers_engine import TransformersEngine

        return TransformersEngine(config)
    if backend != "vllm":
        raise EngineUnavailableError(f"unknown backend {backend!r}")
    return VllmEngine(config)
