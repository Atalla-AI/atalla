"""Model allowlist. A model is `validated` only after GPU evidence for that exact revision exists."""

from .protocol import ModelInfo

# Revision is None until the commit is confirmed from the Hugging Face hub; no entry is validated.
# Revision confirmed from the Hugging Face hub on 2026-12-15 (public, ungated, Apache-2.0). `validated_backends` lists only backends with
# recorded GPU evidence for this exact revision, each from one molab SM120 session: the Transformers reference backend (2026-12-15) and
# the admitted Triton-only vLLM build (2026-12-16, see admission.py).
_CANDIDATES = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"license": "apache-2.0", "est_vram_mib": 2048,
                                   "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
                                   "validated_backends": ("transformers-reference", "vllm")},
    # Qwen3.5-4B (hybrid linear-attention + full-attention, multimodal-capable checkpoint). Official card: Apache-2.0, ungated. Pinned to the
    # commit c7429d5a (weights byte-identical to the 851bf6e8 branch head: same LFS object ids). Atalla serves it TEXT ONLY (the vision tower is
    # not loaded) with thinking disabled in the chat template. `validated_backends` lists "vllm" since 2026-12-18: the exact revision ran
    # through VllmEngine from the installed a15 wheel on the RTX PRO 6000 (12/12 engine checks incl. asserted long-context retrieval; FP16, 4096 ctx).
    "Qwen/Qwen3.5-4B": {"license": "apache-2.0", "est_vram_mib": 12288,
                        "revision": "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97",
                        "validated_backends": ("vllm",),
                        "engine_args": {"language_model_only": True},
                        "chat_template_kwargs": {"enable_thinking": False}},
    # Qwen3.5-27B-FP8 (official block-wise FP8, 30.9 GB of weights, Apache-2.0, ungated; same hybrid linear/full-attention family as the 4B).
    # `validated_backends` lists "vllm" since 2026-12-29: the exact revision served through the session chat path (ChatService + SessionChatEngine)
    # from the INSTALLED PyPI wheel 0.1.0a21 on the RTX PRO 6000 (12 checks: identity, arithmetic, instruction, 2.1k-token needle retrieval, token
    # cap and exact token count, cancel then serve again, frame order, session-grounded answers, one model load, no error frame; max_model_len 4096,
    # FP8 weights; bf16 weights, 55.6 GB, exceed the session's 0.5 model share).
    "Qwen/Qwen3.5-27B-FP8": {"license": "apache-2.0", "est_vram_mib": 44000,
                             "revision": "97f5941bf617e31c5e237364a8602ce3f03a551a",
                             "validated_backends": ("vllm",),
                             "engine_args": {"language_model_only": True},
                             "chat_template_kwargs": {"enable_thinking": False}},
}


def engine_args(model_id: str) -> dict:
    """Extra vLLM engine arguments this model needs (e.g. text-only mode). Fixed in code, never taken from a request."""
    return dict(_CANDIDATES[model_id].get("engine_args", {}))


def chat_template_kwargs(model_id: str) -> dict:
    return dict(_CANDIDATES[model_id].get("chat_template_kwargs", {}))


def validated_on(model_id: str, backend: str) -> bool:
    """True only when the allowlist records GPU evidence for this exact pinned revision on `backend`."""
    meta = _CANDIDATES.get(model_id)
    return bool(meta) and backend in meta["validated_backends"]


def pinned_revision(model_id: str) -> str:
    if model_id not in _CANDIDATES:
        raise ValueError(f"model {model_id!r} is not on the Atalla allowlist")
    return _CANDIDATES[model_id]["revision"]


def allowed_models() -> list[str]:
    return sorted(_CANDIDATES)


def model_info(model_id: str, revision: str) -> ModelInfo:
    if model_id not in _CANDIDATES:
        raise ValueError(f"model {model_id!r} is not on the Atalla allowlist")
    meta = _CANDIDATES[model_id]
    return ModelInfo(model_id=model_id, revision=revision, license=meta["license"], dtype="bfloat16",
                     est_vram_mib=meta["est_vram_mib"], validated=False,
                     validated_backends=tuple(meta["validated_backends"]))
