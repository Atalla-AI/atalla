"""Validated chat event schema (additive versions; unknown fields are rejected)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "atalla.inference/1"

# Mirrors the Studio states: OFFLINE, CONNECTING, MODEL_LOADING, READY, GENERATING, ERROR, AUTH_REQUIRED.
State = Literal["OFFLINE", "CONNECTING", "MODEL_LOADING", "READY", "GENERATING", "ERROR", "AUTH_REQUIRED"]
# How trustworthy a result is. MOCKED output must never be shown as a model's answer.
Provenance = Literal["MOCKED", "GPU_VALIDATED", "UNVERIFIED"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = SCHEMA_VERSION


class ChatMessage(_Model):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=32_000)


class ChatRequest(_Model):
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")  # idempotency key
    workspace_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    model_id: str
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=128, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Explicit opt-in dataset context: metadata only, never raw rows by default.
    dataset_ids: list[str] = Field(default_factory=list, max_length=8)


class ChatDelta(_Model):
    request_id: str
    index: int = Field(ge=0)
    text: str
    final: bool = False
    provenance: Provenance = "UNVERIFIED"


class ChatResponse(_Model):
    request_id: str
    model_id: str
    text: str
    finish_reason: Literal["stop", "length", "cancelled", "error"]
    provenance: Provenance
    tool_proposals: list["ToolProposal"] = Field(default_factory=list)


class ModelInfo(_Model):
    model_id: str
    revision: str
    license: str
    dtype: Literal["bfloat16", "float16"]
    est_vram_mib: int
    validated: bool  # True only with GPU evidence for this exact revision on the SERVED backend
    validated_backends: tuple[str, ...] = ()  # backends with recorded GPU evidence for this revision (e.g. the Transformers reference)


class RuntimeHealth(_Model):
    state: State
    provenance: Provenance
    backend: str | None = None
    detail: str = ""
    model_id: str | None = None      # the model the engine is actually serving now (structured; `detail` stays free text)
    revision: str | None = None
    session_id: str | None = None


class ToolProposal(_Model):
    proposal_id: str
    tool: str
    arguments: dict
    mutating: bool
    requires_confirmation: bool = True


class ToolApproval(_Model):
    proposal_id: str
    approved: bool
    workspace_id: str


class InferenceEvidence(_Model):
    status: Literal["INFERENCE_NOT_RUN", "MODEL_NOT_DOWNLOADED", "CPU_VALIDATED", "GPU_VALIDATED", "BLOCKED"]
    provenance: Provenance
    model_id: str | None = None
    model_revision: str | None = None
    backend: str | None = None
    source_commit: str | None = None
    detail: str = ""


ChatResponse.model_rebuild()
