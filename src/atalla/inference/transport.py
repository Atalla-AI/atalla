"""Local chat transport for Atalla Studio: server-sent events over the existing authenticated loopback runtime.

This module holds the *logic* (validation, event framing, cancel, idempotency, tool approval). The HTTP plumbing, token, Host/Origin checks
and rate limit stay in ``atalla.runtime.local_api``. Nothing here opens a socket, loads a model or imports a heavy runtime.

Honesty rules: with no engine configured the state is OFFLINE; a MOCKED engine is reported as ``provenance: MOCKED`` on every event and is never READY
as a real backend; providers that are not set up say ``NOT_CONFIGURED``. A tool proposal is only ever a proposal: approving one records the decision and
returns ``executed: false``; the Studio then uses its own existing, separately authorized endpoints.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator

from pydantic import ValidationError

from ..exceptions import EngineUnavailableError, SecurityError
from . import models, tools
from .engine import Engine
from .protocol import ChatRequest, ToolApproval, ToolProposal

EVENT_SCHEMA = "atalla.chat-event/1"
MAX_PENDING_PROPOSALS = 64
MAX_SEEN_REQUESTS = 512


def frame(event: str, seq: int, **data) -> bytes:
    """One SSE frame. `seq` is strictly increasing per stream so a client can detect loss and reordering."""
    payload = json.dumps({"schema": EVENT_SCHEMA, "seq": seq, **data}, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n".encode()


class ChatError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class ChatService:
    def __init__(self, engine: Engine | None = None, workspace_id: str = "local"):
        self.engine = engine
        self.workspace_id = workspace_id
        self._lock = threading.Lock()
        self._seen: OrderedDict[str, float] = OrderedDict()       # request_id -> time (idempotency: a request id is used once)
        self._active: set[str] = set()
        self._proposals: OrderedDict[str, ToolProposal] = OrderedDict()
        self._slot = threading.BoundedSemaphore(1)                # one generation at a time (backpressure: others get 429)

    # --- status ------------------------------------------------------------------------------------------------------------------------
    def status(self) -> dict:
        if self.engine is None:
            health = {"state": "OFFLINE", "provenance": "UNVERIFIED", "backend": None, "detail": "no inference backend is configured"}
        else:
            health = self.engine.health().model_dump(exclude={"schema_version"})
        listed = []
        for model_id in models.allowed_models():
            info = models.model_info(model_id, models.pinned_revision(model_id))
            listed.append(info.model_dump(exclude={"schema_version"}))
        providers = [
            {"id": "mock" if health["provenance"] == "MOCKED" else "local", "state": health["state"], "provenance": health["provenance"],
             "backend": health["backend"], "detail": health["detail"]},
            {"id": "local-gpu", "state": "NOT_CONFIGURED", "detail": "no validated local GPU backend is registered in this runtime"},
            {"id": "remote-serving-host", "state": "NOT_CONFIGURED", "detail": "needs a separately provisioned and authorized serving host"},
        ]
        if self.engine is not None and health["provenance"] != "MOCKED":
            providers = providers[1:]
        return {"schema": EVENT_SCHEMA, **health, "workspace_id": self.workspace_id, "models": listed, "providers": providers,
                "tools": {name: {"arguments": list(spec.arguments), "mutating": spec.mutating} for name, spec in tools.TOOLS.items()}}

    # --- chat stream -------------------------------------------------------------------------------------------------------------------
    def validate(self, body: dict) -> ChatRequest:
        try:
            request = ChatRequest(**body)
        except (ValidationError, TypeError) as error:
            raise ChatError(422, "invalid chat request: " + str(error).splitlines()[0]) from None
        if request.workspace_id != self.workspace_id:
            raise ChatError(403, "workspace mismatch")
        if request.model_id not in models.allowed_models():
            raise ChatError(422, "model is not on the Atalla allowlist")
        if self.engine is None:
            raise ChatError(503, "no inference backend is configured (OFFLINE)")
        with self._lock:
            if request.request_id in self._seen:
                raise ChatError(409, "request_id was already used (idempotency)")
            self._seen[request.request_id] = time.monotonic()
            while len(self._seen) > MAX_SEEN_REQUESTS:
                self._seen.popitem(last=False)
        return request

    def acquire(self) -> None:
        if not self._slot.acquire(blocking=False):
            raise ChatError(429, "another generation is running")

    def stream(self, request: ChatRequest) -> Iterator[bytes]:
        """Yield SSE frames. The caller must have called `acquire()`; the slot is released when the generator ends or is closed."""
        seq = 0
        provenance = "UNVERIFIED"
        try:
            with self._lock:
                self._active.add(request.request_id)
            health = self.engine.health()
            provenance = health.provenance
            yield frame("status", seq, state="GENERATING", request_id=request.request_id, provenance=provenance, backend=health.backend)
            seq += 1
            text_parts: list[str] = []
            cancelled = False
            try:
                for delta in self.engine.stream(request):
                    provenance = delta.provenance
                    text_parts.append(delta.text)
                    yield frame("delta", seq, request_id=request.request_id, index=delta.index, text=delta.text, provenance=provenance)
                    seq += 1
            except EngineUnavailableError as error:
                yield frame("error", seq, request_id=request.request_id, code="ENGINE_UNAVAILABLE", message=str(error)[:300])
                return
            if getattr(self.engine, "was_cancelled", lambda _r: False)(request.request_id):
                cancelled = True
            for proposal in self._propose(request, provenance):
                yield frame("proposal", seq, request_id=request.request_id, proposal=proposal.model_dump(exclude={"schema_version"}), provenance=provenance)
                seq += 1
            yield frame("done", seq, request_id=request.request_id, finish="cancelled" if cancelled else "stop", tokens=len(text_parts), provenance=provenance)
        finally:
            # GeneratorExit (client went away) lands here: stop the engine so the GPU is not left generating for nobody.
            if self.engine is not None:
                try:
                    self.engine.cancel(request.request_id)
                except (EngineUnavailableError, NotImplementedError):
                    pass
            with self._lock:
                self._active.discard(request.request_id)
            self._slot.release()

    def _propose(self, request: ChatRequest, provenance: str) -> list[ToolProposal]:
        """MOCKED engines emit scripted proposals so the Studio workflow can be tested; a real engine's proposals will come from its validated
        structured output. Both are proposals only."""
        if provenance != "MOCKED" or not request.dataset_ids:
            return []
        last = request.messages[-1].content.lower()
        made: list[ToolProposal] = []
        dataset = request.dataset_ids[0]
        if "missing" in last or "profile" in last:
            made.append(ToolProposal(proposal_id=f"{request.request_id}-p1", tool="dataset_profile", arguments={"dataset_id": dataset}, mutating=False))
        if "rule" in last or "save" in last:
            made.append(ToolProposal(proposal_id=f"{request.request_id}-p2", tool="pipeline_draft_save",
                                     arguments={"pipeline_id": "tickets-quality", "spec": "drop rows where status is null"}, mutating=True))
        with self._lock:
            for proposal in made:
                self._proposals[proposal.proposal_id] = proposal
            while len(self._proposals) > MAX_PENDING_PROPOSALS:
                self._proposals.popitem(last=False)
        return made

    # --- cancel and approval -----------------------------------------------------------------------------------------------------------
    def cancel(self, body: dict) -> dict:
        request_id = str(body.get("request_id", ""))
        with self._lock:
            active = request_id in self._active
        if active and self.engine is not None:
            self.engine.cancel(request_id)
        return {"request_id": request_id, "cancelled": active}

    def approve(self, body: dict) -> dict:
        try:
            approval = ToolApproval(**body)
        except (ValidationError, TypeError) as error:
            raise ChatError(422, "invalid approval: " + str(error).splitlines()[0]) from None
        with self._lock:
            proposal = self._proposals.pop(approval.proposal_id, None)       # single use: an approval cannot be replayed
        if proposal is None:
            raise ChatError(404, "no such pending proposal (unknown, expired or already decided)")
        try:
            spec = tools.authorize(proposal, approval, self.workspace_id)
        except SecurityError as error:
            return {"proposal_id": approval.proposal_id, "decision": "REJECTED", "reason": str(error), "executed": False}
        return {"proposal_id": approval.proposal_id, "decision": "APPROVED", "tool": spec.name, "mutating": spec.mutating, "executed": False,
                "arguments": proposal.arguments,
                "next": "the client may now call its own authorized endpoint for this action; the chat transport never executes tools"}
