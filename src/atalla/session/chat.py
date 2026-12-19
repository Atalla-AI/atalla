"""The runtime's chat engine when a persistent session owns the model: Studio chat reaches the SAME loaded model, never a second copy.

``close`` deliberately does nothing: ending the relay worker or the runtime must not unload the session's model.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator

from ..exceptions import EngineUnavailableError
from ..inference.protocol import ChatDelta, ChatRequest, RuntimeHealth
from .client import GpuSession
from .protocol import SessionError


class SessionChatEngine:
    def __init__(self, session: GpuSession, model_id: str = "Qwen/Qwen3.5-4B"):
        self.session, self.model_id = session, model_id
        self._cancelled: set[str] = set()
        self._finished: dict[str, str] = {}

    def health(self) -> RuntimeHealth:
        try:
            status = self.session.status()
        except SessionError as error:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail=error.message)
        model = status.get("model")
        if not model:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail="the session has no model loaded")
        return RuntimeHealth(state="READY", provenance=model.get("provenance", "UNVERIFIED"), backend="vllm",
                             detail=f"persistent session {status['session_id']}")

    def load(self) -> dict:
        try:
            return self.session.model.load(self.model_id)
        except SessionError as error:
            raise EngineUnavailableError(error.message) from None

    def unload(self) -> dict:
        try:
            return self.session.model.unload()
        except SessionError as error:
            raise EngineUnavailableError(error.message) from None

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        items: queue.Queue = queue.Queue()

        def run() -> None:
            try:
                reply = self.session._request("generate", {
                    "messages": [{"role": m.role, "content": m.content} for m in request.messages], "max_tokens": request.max_tokens,
                    "temperature": request.temperature, "request_id": request.request_id}, on_event=lambda e: items.put(e["text"]))
                self._finished[request.request_id] = reply["finish_reason"]
                items.put(None)
            except BaseException as error:
                items.put(error)

        threading.Thread(target=run, daemon=True).start()
        index, ended = 0, False
        try:
            while (item := items.get(timeout=330)) is not None:
                if isinstance(item, BaseException):
                    ended = True
                    raise EngineUnavailableError(str(item)[:300])
                yield ChatDelta(request_id=request.request_id, index=index, text=item, provenance="UNVERIFIED")
                index += 1
            ended = True
        finally:
            if not ended:   # the browser stopped listening: stop this generation only
                self.cancel(request.request_id)

    def cancel(self, request_id: str) -> None:
        self._cancelled.add(request_id)
        try:
            self.session.model.cancel(request_id)
        except SessionError:
            pass

    def was_cancelled(self, request_id: str) -> bool:
        return request_id in self._cancelled

    def finish_reason(self, request_id: str) -> str | None:
        reason = self._finished.get(request_id)
        return reason if reason in ("stop", "length") else None

    def propose(self, request: ChatRequest) -> list:
        return []

    def close(self) -> None:
        pass
