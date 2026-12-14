"""Model allowlist. A model is `validated` only after GPU evidence for that exact revision exists."""

from .protocol import ModelInfo

# Revision is None until the commit is confirmed from the Hugging Face hub; no entry is validated.
_CANDIDATES = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"license": "apache-2.0", "est_vram_mib": 2048},
}


def allowed_models() -> list[str]:
    return sorted(_CANDIDATES)


def model_info(model_id: str, revision: str) -> ModelInfo:
    if model_id not in _CANDIDATES:
        raise ValueError(f"model {model_id!r} is not on the Atalla allowlist")
    meta = _CANDIDATES[model_id]
    return ModelInfo(model_id=model_id, revision=revision, license=meta["license"], dtype="bfloat16",
                     est_vram_mib=meta["est_vram_mib"], validated=False)
