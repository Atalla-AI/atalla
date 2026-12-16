from pydantic import BaseModel, ConfigDict, Field, model_validator


class InferenceConfig(BaseModel):
    """Single-GPU, conservative defaults. No tensor/pipeline parallelism, no remote code."""

    model_config = ConfigDict(extra="forbid")
    model_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")  # immutable commit, never a branch name
    dtype: str = "bfloat16"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_model_len: int = Field(default=2048, ge=128, le=8192)
    gpu_memory_utilization: float = Field(default=0.10, gt=0.0, le=0.5)
    max_num_seqs: int = Field(default=1, ge=1, le=4)
    trust_remote_code: bool = False
    enforce_eager: bool = True
    request_timeout_s: float = Field(default=120.0, gt=0.0, le=3600.0)   # wall-clock limit for one generation, stalls included
    attention_backend: str = "TRITON_ATTN"   # the only backend the Atalla vLLM build ships (no FlashAttention, FlashInfer or FlashMLA)

    @model_validator(mode="after")
    def _single_gpu(self):
        if self.tensor_parallel_size != 1 or self.pipeline_parallel_size != 1:
            raise ValueError("only TP=1/PP=1 on one verified GPU is supported")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is not permitted")
        if self.dtype not in ("bfloat16", "float16"):
            raise ValueError("dtype must be bfloat16 or float16")
        if self.attention_backend != "TRITON_ATTN":
            raise ValueError("attention_backend must be TRITON_ATTN: the Atalla vLLM build is Triton-attention only")
        return self
