"""Transformers reference engine. It exists so a real small model can answer while the Atalla-owned vLLM build is blocked.

It is a REFERENCE: it never replaces the vLLM objective, never reports a vLLM label, and its replies carry provenance UNVERIFIED because this class has
not run on a GPU yet (the December 15 notebook run used equivalent notebook code, not this class). Importing this module loads no heavy runtime;
``torch``/``transformers``/``huggingface_hub`` are imported only inside ``_HFBackend`` methods. No Hugging Face token is ever passed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Protocol

from ..exceptions import EngineUnavailableError
from . import models
from .config import InferenceConfig
from .protocol import ChatDelta, ChatRequest, RuntimeHealth

BACKEND_NAME = "transformers-reference"


class Backend(Protocol):
    def generate_stream(self, messages: list[dict], max_tokens: int, temperature: float, should_stop: Callable[[], bool]) -> Iterator[str]: ...
    def close(self) -> None: ...


class _HFBackend:
    """The real generation path. Not exercised by CPU tests (they use a fake Backend); GPU evidence is separate."""

    def __init__(self, config: InferenceConfig, model_dir: str | None = None):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise EngineUnavailableError("no CUDA device is available for the Transformers reference engine")
        directory = model_dir or snapshot_download(config.model_id, revision=config.revision, token=False,   # token=False: never send a credential
                                                   allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=False, token=False)
        dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16
        self._model = AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, trust_remote_code=False, use_safetensors=True, token=False).to("cuda").eval()

    def generate_stream(self, messages, max_tokens, temperature, should_stop):
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        torch = self._torch
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = self._tokenizer(text, return_tensors="pt").to("cuda")
        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return should_stop()

        options = {"do_sample": temperature > 0.0, "max_new_tokens": max_tokens, "pad_token_id": self._tokenizer.eos_token_id,
                   "stopping_criteria": StoppingCriteriaList([Stop()]), "streamer": streamer}
        if temperature > 0.0:
            options["temperature"] = temperature

        failure: list[BaseException] = []

        def run():
            try:
                with torch.inference_mode():
                    self._model.generate(**encoded, **options)
            except BaseException as error:   # without this the streamer is never ended and the consumer waits forever
                failure.append(error)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            yield from streamer
        finally:
            thread.join(timeout=30)
        if failure:
            raise EngineUnavailableError(f"generation failed: {type(failure[0]).__name__}") from None

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        self._torch.cuda.empty_cache()


class TransformersEngine:
    def __init__(self, config: InferenceConfig, backend: Backend | None = None, model_dir: str | None = None):
        self.config = config
        self._injected = backend          # a test seam; adopted only by load(), after the allowlist and revision checks
        self._backend: Backend | None = None
        self._model_dir = model_dir
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()
        self._busy = threading.Lock()

    def load(self) -> None:
        if self.config.model_id not in models.allowed_models():
            raise EngineUnavailableError("model is not on the Atalla allowlist")
        if self.config.revision != models.pinned_revision(self.config.model_id):
            raise EngineUnavailableError("revision differs from the pinned, evidence-backed revision")
        if self._injected is not None:
            self._backend = self._injected
        elif self._backend is None:
            try:
                self._backend = _HFBackend(self.config, self._model_dir)
            except ImportError as error:
                raise EngineUnavailableError(f"a required package is missing: {error.name}") from None

    def health(self) -> RuntimeHealth:
        if self._backend is None:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", backend=BACKEND_NAME, detail="model not loaded")
        return RuntimeHealth(state="READY", provenance="UNVERIFIED", backend=BACKEND_NAME,
                             detail="Transformers reference backend: not vLLM, not yet run on a GPU through this class")

    def was_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._cancelled

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if self._backend is None:
            raise EngineUnavailableError("model not loaded")
        if request.model_id != self.config.model_id:
            raise EngineUnavailableError("request model differs from the loaded model")
        if not self._busy.acquire(blocking=False):
            raise EngineUnavailableError("the engine serves one generation at a time")
        try:
            messages = [{"role": m.role, "content": m.content} for m in request.messages]
            for index, piece in enumerate(self._backend.generate_stream(messages, request.max_tokens, request.temperature,
                                                                        lambda: self.was_cancelled(request.request_id))):
                if piece:
                    yield ChatDelta(request_id=request.request_id, index=index, text=piece, provenance="UNVERIFIED")
        finally:
            self._busy.release()

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled.add(request_id)

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
        self._backend = None
