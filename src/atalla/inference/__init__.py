"""Optional Atalla LLM inference. Importing this loads no GPU, torch or vLLM module.

Status: the typed API, safety layer and a clearly MOCKED engine are CPU-validated.
No real model has run through this package yet (INFERENCE_NOT_RUN). Heavy runtimes
are imported lazily and only inside ``VllmEngine.load``.
"""

from .config import InferenceConfig
from .engine import Engine, FakeInferenceEngine, VllmEngine, create_engine
from .remote import RemoteConfig, RemoteProvider
from .protocol import (ChatDelta, ChatRequest, ChatResponse, InferenceEvidence, ModelInfo,
                       RuntimeHealth, ToolApproval, ToolProposal)

__all__ = ["InferenceConfig", "Engine", "FakeInferenceEngine", "VllmEngine", "create_engine",
           "ChatDelta", "ChatRequest", "ChatResponse", "InferenceEvidence", "ModelInfo",
           "RuntimeHealth", "ToolApproval", "ToolProposal", "RemoteConfig", "RemoteProvider"]
