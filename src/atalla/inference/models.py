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
}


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
