"""The long-lived model process: one :class:`~atalla.inference.engine.VllmEngine`, loaded once and reused for every request."""

from __future__ import annotations

import json
import os
import sys
import time

from ..inference.config import InferenceConfig
from ..inference.protocol import ChatRequest
from . import worker_base
from .protocol import SessionError


class MockModel:
    """MOCKED: CPU tests only. It answers from a script and can never be mistaken for a model."""

    provenance = "MOCKED"

    def __init__(self, script: list[str]):
        self.script, self.cancelled = list(script), set()

    def stream(self, messages, max_tokens, temperature, request_id):
        reply = self.script.pop(0) if self.script else "MOCKED reply"
        for index in range(0, len(reply), 4):
            if request_id in self.cancelled:
                return
            yield reply[index:index + 4]

    def json(self, messages, schema, max_tokens, request_id):
        return self.script.pop(0) if self.script else '{"calls": []}'

    def cancel(self, request_id):
        self.cancelled.add(request_id)

    def close(self):
        pass


class VllmModel:
    @property
    def provenance(self) -> str:
        return self.engine._label   # from the allowlist evidence for the served model, not a constant

    def token_count(self, request_id):
        return self.engine.token_count(request_id)

    def finish_reason(self, request_id):
        return self.engine.finish_reason(request_id)   # "stop" or "length" as vLLM reported it

    def __init__(self, config: dict):
        from ..inference import models
        from ..inference.engine import VllmEngine

        self.engine = VllmEngine(InferenceConfig(
            model_id=config["model_id"], revision=models.pinned_revision(config["model_id"]), dtype="float16",
            max_model_len=config["max_model_len"], gpu_memory_utilization=config["gpu_memory_utilization"], request_timeout_s=240.0))
        self.engine.load()
        self.model_id = config["model_id"]

    def _request(self, messages, max_tokens, temperature, request_id):
        return ChatRequest(request_id=request_id, workspace_id="session", model_id=self.model_id, messages=messages, max_tokens=max_tokens,
                           temperature=temperature)

    def stream(self, messages, max_tokens, temperature, request_id):
        for delta in self.engine.stream(self._request(messages, max_tokens, temperature, request_id)):
            yield delta.text

    def json(self, messages, schema, max_tokens, request_id):
        return self.engine._backend.generate_json(messages, schema, max_tokens, lambda: self.engine.was_cancelled(request_id))

    def cancel(self, request_id):
        self.engine.cancel(request_id)

    def close(self):
        self.engine.close()


def handlers(model, config: dict, load_s: float) -> dict:
    served = {"requests": 0}

    def generate(args: dict, emit) -> dict:
        request_id, started, first, parts = args["request_id"], time.perf_counter(), None, []
        for piece in model.stream(args["messages"], int(args.get("max_tokens", 512)), float(args.get("temperature", 0.0)), request_id):
            first = first if first is not None else time.perf_counter() - started
            parts.append(piece)
            emit({"type": "delta", "text": piece})
        served["requests"] += 1
        total = time.perf_counter() - started
        cancelled = bool(getattr(model, "engine", None) and model.engine.was_cancelled(request_id)) or request_id in getattr(model, "cancelled", ())
        return {"text": "".join(parts), "finish_reason": "cancelled" if cancelled else (getattr(model, "finish_reason", lambda _r: None)(request_id) or "stop"), "ttft_s": round(first or total, 4),
                "total_s": round(total, 4), "chunks": len(parts), "provenance": model.provenance,
                "tokens": getattr(model, "token_count", lambda _r: None)(request_id), "model_id": config.get("model_id")}

    def structured(args: dict, emit) -> dict:
        text = model.json(args["messages"], args["schema"], int(args.get("max_tokens", 512)), args["request_id"])
        served["requests"] += 1
        try:
            return {"value": json.loads(text)}
        except ValueError:
            raise SessionError("FAILED", "the model did not return valid JSON") from None

    def cancel(args: dict, emit) -> dict:
        model.cancel(str(args.get("request_id")))
        return {"cancelled": True}

    def state(args: dict, emit) -> dict:
        return {"model_id": config.get("model_id"), "pid": os.getpid(), "load_s": load_s, "requests": served["requests"],
                "max_model_len": config.get("max_model_len"), "provenance": model.provenance}

    return {"generate": generate, "json": structured, "cancel": cancel, "state": state}


def main(argv: list[str]) -> None:
    source, out = worker_base.channel()
    config = json.loads(argv[0])
    started = time.perf_counter()
    model = MockModel(config.get("script", [])) if config["backend"] == "mock" else VllmModel(config)
    load_s = round(time.perf_counter() - started, 2)
    try:
        worker_base.serve(source, out, handlers(model, config, load_s), inline=("cancel",), ready={"load_s": load_s, "pid": os.getpid()})
    finally:
        model.close()


if __name__ == "__main__":
    main(sys.argv[1:])
