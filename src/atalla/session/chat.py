"""The runtime's chat engine when a persistent session owns the model: Studio chat reaches the SAME loaded model, never a second copy.

``close`` deliberately does nothing: ending the relay worker or the runtime must not unload the session's model.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator

from ..exceptions import EngineUnavailableError
from ..inference.protocol import ChatDelta, ChatRequest, RuntimeHealth
from .briefing import briefing
from .client import GpuSession
from .protocol import SessionError

MAX_HISTORY_CHARS = 8000   # with the briefing and the reply this stays inside the 4096-token context
CHAT_PROMPT = ("You are the assistant in Atalla Studio, a GPU data engineering workspace. Use the session facts below for anything about "
               "this session and say when they do not cover it. You cannot run operations or see table rows from this chat; for figures "
               "computed from the data, point to GPU workspace, Ask. Do not invent relationships between objects. "
               "Answer in plain text without Markdown, in at most 200 words.\n\n")


class SessionChatEngine:
    def __init__(self, session: GpuSession, model_id: str = "Qwen/Qwen3.5-4B"):
        self.session, self.model_id = session, model_id
        self._cancelled: set[str] = set()
        self._finished: dict[str, str] = {}
        self._tokens: dict[str, int] = {}

    def health(self) -> RuntimeHealth:
        try:
            status = self.session.status()
        except SessionError as error:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail=error.message)
        model = status.get("model")
        if not model:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", detail="the session has no model loaded")
        # Studio picks the served model from the start of this text
        served = model.get("model_id") or self.model_id
        return RuntimeHealth(state="READY", provenance=model.get("provenance", "UNVERIFIED"), backend="vllm",
                             detail=f"{served} in persistent session {status['session_id']}",
                             model_id=served, revision=model.get("revision"), session_id=status.get("session_id"))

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

    def _messages(self, request: ChatRequest) -> list[dict]:
        """One system message (session facts, then any dataset note) followed by the newest turns that fit."""
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        notes = [m["content"] for m in messages if m["role"] == "system"]
        turns = [m for m in messages if m["role"] != "system"]
        while len(turns) > 1 and sum(len(m["content"]) for m in turns) > MAX_HISTORY_CHARS:
            turns.pop(0)
        while len(turns) > 1 and turns[0]["role"] != "user":
            turns.pop(0)
        try:
            status = self.session.status()
            model_id = (status.get("model") or {}).get("model_id") or self.model_id
            facts = CHAT_PROMPT + briefing(status, self.session._request("objects", {}, timeout=15), model_id)
        except SessionError:
            facts = None   # a busy data worker must not block the chat
        system = "\n\n".join([*([facts] if facts else []), *notes])
        return [*([{"role": "system", "content": system}] if system else []), *turns]

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        items: queue.Queue = queue.Queue()
        messages = self._messages(request)
        try:   # the label comes from the model worker's own report for the model it actually serves
            label = (self.session.status().get("model") or {}).get("provenance") or "UNVERIFIED"
        except SessionError:
            label = "UNVERIFIED"
        label = label if label in ("MOCKED", "GPU_VALIDATED", "UNVERIFIED") else "UNVERIFIED"

        def run() -> None:
            try:
                reply = self.session._request("generate", {
                    "messages": messages, "max_tokens": request.max_tokens,
                    "temperature": request.temperature, "request_id": request.request_id}, on_event=lambda e: items.put(e["text"]))
                self._finished[request.request_id] = reply["finish_reason"]
                if isinstance(reply.get("tokens"), int):
                    self._tokens[request.request_id] = reply["tokens"]
                    while len(self._tokens) > 512:
                        self._tokens.pop(next(iter(self._tokens)))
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
                yield ChatDelta(request_id=request.request_id, index=index, text=item, provenance=label)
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

    def token_count(self, request_id: str) -> int | None:
        return self._tokens.get(request_id)

    def was_cancelled(self, request_id: str) -> bool:
        return request_id in self._cancelled

    def finish_reason(self, request_id: str) -> str | None:
        reason = self._finished.get(request_id)
        return reason if reason in ("stop", "length") else None

    def propose(self, request: ChatRequest) -> list:
        return []

    def close(self) -> None:
        pass
