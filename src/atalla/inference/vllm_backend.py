"""vLLM backend for ``VllmEngine``: the only module that imports vLLM, and only inside ``VllmBackend.__init__``.

It drives ``vllm.v1.engine.async_llm.AsyncLLM`` (verified against the pinned vLLM v0.25.1 source, commit 752a3a50: ``AsyncLLM.from_engine_args``,
``generate(prompt, sampling_params, request_id)`` as an async generator, ``abort(request_id)``, ``shutdown()``, ``RequestOutputKind.DELTA``)
from a private event-loop thread and exposes a plain synchronous token iterator.

Status: UNVERIFIED. Nothing here has run against a real vLLM build or a GPU; CPU tests replace the ``vllm`` modules with a fake and are labeled MOCKED.
Single GPU only (TP=1/PP=1, enforced by ``InferenceConfig``); no remote code; no credential is passed to any library call.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator

from ..exceptions import EngineUnavailableError
from . import models
from .config import InferenceConfig

_DONE = object()
LOAD_TIMEOUT_S = 900.0
ABORT_TIMEOUT_S = 15.0
POLL_S = 0.1   # how often a waiting consumer looks at cancel/deadline; independent of whether the engine produces anything


class VllmBackend:
    def __init__(self, config: InferenceConfig):
        # The Atalla build ships no FlashInfer. Upstream's top-k/top-p sampler probes it unless this switch is off, and the probe fails on
        # the build's placeholder class (GPU run 2026-12-16: AttributeError at engine start). Set before vLLM starts its worker processes.
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        # The tensor-descriptor attention path fails to compile on SM 12.0 (290 upstream cases); upstream enables it only on Intel XPU.
        # An inherited override must not turn it on.
        os.environ["VLLM_TRITON_ATTN_USE_TD"] = "0"
        from transformers import AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM

        self._config = config
        self._sampling_params, self._delta = SamplingParams, RequestOutputKind.DELTA
        self._tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.revision, trust_remote_code=False, token=False)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="atalla-vllm-loop", daemon=True)
        self._thread.start()
        args = AsyncEngineArgs(model=config.model_id, revision=config.revision, dtype=config.dtype, max_model_len=config.max_model_len,
                               gpu_memory_utilization=config.gpu_memory_utilization, max_num_seqs=config.max_num_seqs,
                               tensor_parallel_size=1, pipeline_parallel_size=1, trust_remote_code=False, enforce_eager=config.enforce_eager,
                               attention_backend=config.attention_backend,
                               **models.engine_args(config.model_id))   # explicit: automatic selection must never reach a Flash-family backend

        async def build():
            return AsyncLLM.from_engine_args(args)
        try:
            self._llm = asyncio.run_coroutine_threadsafe(build(), self._loop).result(LOAD_TIMEOUT_S)
        except BaseException:
            self._stop_loop()
            raise

    def _stop_loop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=10)

    @property
    def errored(self) -> bool:
        """True when vLLM reports its engine dead; the process needs a reload."""
        return bool(getattr(self._llm, "errored", False))

    def _fit(self, messages: list[dict], max_tokens: int) -> tuple[str, int]:
        """Render the prompt inside the context window: drop the oldest turns first (system messages and the latest message stay),
        then shorten the reply. A latest message that cannot fit at all is refused, never silently cut."""
        messages, window = list(messages), self._config.max_model_len
        while True:
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                         **models.chat_template_kwargs(self._config.model_id))
            used = len(self._tokenizer.encode(prompt, add_special_tokens=False))
            if used + max_tokens <= window:
                return prompt, max_tokens
            older = [i for i, m in enumerate(messages[:-1]) if m["role"] != "system"]
            if not older:
                break
            first = older[0]
            del messages[first]
            if first < len(messages) - 1 and messages[first]["role"] == "assistant":   # never start history with an orphaned reply
                del messages[first]
        if used >= window:
            raise EngineUnavailableError(f"the message needs {used} tokens; the context window is {window}")
        return prompt, window - used

    def generate_stream(self, messages: list[dict], max_tokens: int, temperature: float, should_stop: Callable[[], bool]) -> Iterator[str]:
        if self._llm is None:
            raise EngineUnavailableError("model not loaded")
        self.last_finish = None
        self.last_tokens = 0      # output tokens counted from vLLM's own token ids (delta mode: only the new ones)
        prompt, max_tokens = self._fit(messages, max_tokens)
        deadline = time.monotonic() + self._config.request_timeout_s
        params = self._sampling_params(max_tokens=max_tokens, temperature=temperature, output_kind=self._delta)
        rid, pieces, llm = f"atalla-{uuid.uuid4().hex}", queue.Queue(), self._llm

        async def run() -> None:
            try:
                async for output in llm.generate({"prompt": prompt}, params, rid):
                    text = output.outputs[0].text if output.outputs else ""
                    if output.outputs:
                        self.last_tokens += len(getattr(output.outputs[0], "token_ids", ()) or ())
                    if text:
                        pieces.put(text)
                    if output.finished:
                        self.last_finish = getattr(output.outputs[0], "finish_reason", None) if output.outputs else None
                        break
            except BaseException as error:  # delivered to the consumer; never swallowed
                pieces.put(error)
            finally:
                pieces.put(_DONE)

        future = asyncio.run_coroutine_threadsafe(run(), self._loop)
        ended = False   # the producer can queue _DONE before its future reads as done, so completion is tracked here
        try:
            while True:
                if should_stop():
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    raise EngineUnavailableError(f"generation exceeded the {self._config.request_timeout_s:g}s request timeout")
                try:
                    item = pieces.get(timeout=min(POLL_S, left))
                except queue.Empty:
                    continue
                if item is _DONE:
                    ended = True
                    break
                if isinstance(item, BaseException):
                    raise EngineUnavailableError(f"vLLM generation failed: {type(item).__name__}") from item
                yield item
        finally:
            if not ended and not future.done():  # consumer stopped early (cancel, disconnect, GeneratorExit): free the request
                try:
                    asyncio.run_coroutine_threadsafe(llm.abort(rid), self._loop).result(ABORT_TIMEOUT_S)
                except Exception:  # abort failure must not mask the original outcome; close() still releases the engine
                    pass
            try:
                future.result(ABORT_TIMEOUT_S)
            except Exception:   # the producer is still blocked on a stuck engine: cancel it (vLLM aborts on CancelledError)
                future.cancel()

    def generate_json(self, messages: list[dict], schema: dict, max_tokens: int, should_stop=lambda: False) -> str:
        """One greedy reply constrained to ``schema`` by vLLM's guided decoding. The text is still untrusted: the caller parses it."""
        from vllm.sampling_params import StructuredOutputsParams

        if self._llm is None:
            raise EngineUnavailableError("model not loaded")
        prompt, max_tokens = self._fit(messages, max_tokens)
        params = self._sampling_params(max_tokens=max_tokens, temperature=0.0, structured_outputs=StructuredOutputsParams(json=schema))
        llm, rid = self._llm, f"atalla-{uuid.uuid4().hex}"

        async def run() -> str:
            text = ""
            async for output in llm.generate({"prompt": prompt}, params, rid):
                if output.finished:
                    text = output.outputs[0].text
            return text

        future = asyncio.run_coroutine_threadsafe(run(), self._loop)
        deadline = time.monotonic() + min(ABORT_TIMEOUT_S * 4, self._config.request_timeout_s)
        try:
            while True:
                try:
                    return future.result(POLL_S)
                except concurrent.futures.TimeoutError:
                    if should_stop():
                        future.cancel()   # cancels the task; AsyncLLM aborts the request
                        return ""
                    if time.monotonic() >= deadline:
                        raise
        except Exception as error:
            future.cancel()
            raise EngineUnavailableError(f"vLLM structured generation failed: {type(error).__name__}") from error

    def close(self) -> None:
        llm, self._llm = self._llm, None
        if llm is not None:
            try:
                llm.shutdown()
            finally:
                self._stop_loop()
        self._tokenizer = None
        try:
            import torch  # already imported by vLLM; imported here only to release cached blocks

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
