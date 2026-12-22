"""Engines. ``FakeInferenceEngine`` is deterministic and labelled MOCKED; it can never report READY
as a real backend. ``VllmEngine`` imports vLLM only inside ``load`` (module ``vllm_backend``) and refuses when gates fail."""

import threading
from collections import OrderedDict
from collections.abc import Iterator
from typing import Protocol

from ..exceptions import EngineUnavailableError
from . import admission, compat, structured
from .config import InferenceConfig
from .protocol import ChatDelta, ChatRequest, ChatResponse, RuntimeHealth, ToolProposal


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
    else:
        reported = getattr(engine, "finish_reason", lambda _r: None)(request.request_id)
        reason = reported or ("length" if len(parts) >= request.max_tokens else "stop")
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


MAX_REMEMBERED = 512
CLOSE_DRAIN_S = 30.0


class VllmEngine:
    """Real vLLM backend. Refuses to load unless every gate passes; its replies are UNVERIFIED until a vLLM run has evidence.

    Gate order: platform (SM 12.0, Python 3.13, vllm+torch installed) -> Atalla model allowlist -> pinned revision -> backend. A backend injected
    by a test replaces only the last step, skips the platform gate, and relabels every reply and the health as MOCKED."""

    def __init__(self, config: InferenceConfig, sm: tuple[int, int] | None = None, torch_cuda: str | None = None, backend=None):
        self.config, self.sm, self.torch_cuda = config, sm, torch_cuda
        self._injected, self._backend = backend, None
        self._cancelled: OrderedDict[str, None] = OrderedDict()   # bounded: ids are remembered, not kept forever
        self._finished: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        self._closing = threading.Event()
        self._tokens: OrderedDict[str, int] = OrderedDict()
        self._admitted = False   # set only when load() verified the installed native modules against the admitted build

    @property
    def _label(self) -> str:
        if self._injected is not None:
            return "MOCKED"
        # GPU_VALIDATED only when the allowlist records GPU evidence for this exact revision on this backend; a candidate model stays UNVERIFIED
        from . import models

        return "GPU_VALIDATED" if self._admitted and models.validated_on(self.config.model_id, "vllm") else "UNVERIFIED"

    def health(self) -> RuntimeHealth:
        if self._backend is None:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail="model not loaded")
        if getattr(self._backend, "errored", False):
            return RuntimeHealth(state="ERROR", provenance=self._label, backend="vllm", detail="the vLLM engine stopped; close and load again")
        detail = "MOCKED backend injected by a test" if self._injected is not None else "vLLM backend: replies are UNVERIFIED (not tied to recorded evidence)"
        return RuntimeHealth(state="READY", provenance=self._label, backend="vllm", detail=detail)

    def load(self):
        self._closing.clear()
        self._admitted = False
        if self._injected is None:
            if self.sm is None and self.torch_cuda is None:
                self.sm, self.torch_cuda = compat.measure()   # measured here, never assumed; unknown stays a refusal
            verdict = compat.check(self.sm, self.torch_cuda)
            if not verdict["ok"]:
                raise EngineUnavailableError("inference refused: " + "; ".join(verdict["problems"]))
            problems = admission.check()
            if problems:
                raise EngineUnavailableError("inference refused: " + "; ".join(problems[:3]))
            self._admitted = True
        from . import models

        if self.config.model_id not in models.allowed_models():
            raise EngineUnavailableError("model is not on the Atalla allowlist")
        if self.config.revision != models.pinned_revision(self.config.model_id):
            raise EngineUnavailableError("revision differs from the pinned, evidence-backed revision")
        if self._injected is not None:
            self._backend = self._injected
        elif self._backend is None:
            try:
                from .vllm_backend import VllmBackend  # lazy: the only place a heavy runtime is imported

                self._backend = VllmBackend(self.config)
            except ImportError as error:
                raise EngineUnavailableError(f"a required package is missing: {error.name}") from None

    def was_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._cancelled

    def token_count(self, request_id: str) -> int | None:
        """Exact output tokens as the backend counted them; None when the backend cannot say (never the number of stream chunks)."""
        with self._lock:
            return self._tokens.get(request_id)

    def finish_reason(self, request_id: str) -> str | None:
        """"stop" or "length" as vLLM reported it, when the request ran to the end."""
        with self._lock:
            return self._finished.get(request_id)

    def propose(self, request: ChatRequest) -> list[ToolProposal]:
        """At most one tool proposal for a request that opted into datasets, from guided JSON. Never executed here."""
        if self._backend is None or not request.dataset_ids or not hasattr(self._backend, "generate_json"):
            return []
        stop = lambda: self._closing.is_set() or self.was_cancelled(request.request_id)   # noqa: E731
        if stop() or not self._busy.acquire(blocking=False):
            return []
        try:
            last = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
            messages = [{"role": "system", "content": structured.proposal_instruction(request.dataset_ids)},
                        {"role": "user", "content": last}]
            text = self._backend.generate_json(messages, structured.proposal_schema(request.dataset_ids), 256, stop)
        finally:
            self._busy.release()
        if stop():
            return []
        return structured.parse_proposal(text, request.dataset_ids)

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if self._backend is None:
            raise EngineUnavailableError("model not loaded")
        if request.model_id != self.config.model_id:
            raise EngineUnavailableError("request model differs from the loaded model")
        if not self._busy.acquire(blocking=False):
            raise EngineUnavailableError("the engine serves one generation at a time")
        try:
            messages = [{"role": m.role, "content": m.content} for m in request.messages]
            backend = self._backend
            stop = lambda: self._closing.is_set() or self.was_cancelled(request.request_id)   # noqa: E731
            pieces = backend.generate_stream(messages, request.max_tokens, request.temperature, stop)
            for index, piece in enumerate(pieces):
                if piece:
                    yield ChatDelta(request_id=request.request_id, index=index, text=piece, provenance=self._label)
            reason = getattr(backend, "last_finish", None)
            counted = getattr(backend, "last_tokens", None)
            with self._lock:
                if isinstance(counted, int) and counted > 0:
                    self._tokens[request.request_id] = counted
                    while len(self._tokens) > MAX_REMEMBERED:
                        self._tokens.popitem(last=False)
            if reason in ("stop", "length"):
                with self._lock:
                    self._finished[request.request_id] = reason
                    while len(self._finished) > MAX_REMEMBERED:
                        self._finished.popitem(last=False)
        finally:
            self._busy.release()

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled[request_id] = None
            while len(self._cancelled) > MAX_REMEMBERED:
                self._cancelled.popitem(last=False)

    def close(self) -> None:
        """Stop the generation in progress, wait for it to leave the backend, then shut vLLM down."""
        self._closing.set()
        drained = self._busy.acquire(timeout=CLOSE_DRAIN_S)
        try:
            backend, self._backend = self._backend, None
            if backend is not None:
                backend.close()
        finally:
            if drained:
                self._busy.release()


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


def create_chat_engine(kind: str | None, model_id: str | None = None, load: bool = True) -> Engine | None:
    """Engine for the runtime's chat transport. ``None``/"none" -> no engine (chat is OFFLINE); "mock" -> the MOCKED engine (fixed text, labelled MOCKED);
    "vllm" -> the real :class:`VllmEngine` on the pinned, allow-listed model, loaded here so a refusal is reported at start and never mid-conversation.
    A refusal raises ``EngineUnavailableError`` (the caller decides to continue OFFLINE); it never falls back to the mock engine."""
    if kind in (None, "none"):
        return None
    if kind == "mock":
        return FakeInferenceEngine()
    if kind != "vllm":
        raise EngineUnavailableError(f"unknown chat engine {kind!r} (none, mock or vllm)")
    from . import models

    model = model_id or sorted(models.allowed_models())[0]
    if model not in models.allowed_models():
        raise EngineUnavailableError("model is not on the Atalla allowlist")
    engine = VllmEngine(InferenceConfig(model_id=model, revision=models.pinned_revision(model)))
    if load:
        engine.load()
    return engine
