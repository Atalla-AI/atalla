"""Profile definitions. A profile is a claim about a capability set; its `evidence` field says how far it is proven.

Channels: observed, candidate, validated, experimental, blocked, stale. `stable` is a pointer to a
hardware-validated profile and is None until real GPU evidence exists; a dry run never sets it.
"""

from __future__ import annotations

PROFILES_SCHEMA = "atalla.profiles/1"
CHANNELS = ("observed", "candidate", "validated", "experimental", "blocked", "stale")

PROFILES = {
    "cpu": {
        "provider": "any", "channel": "validated", "evidence": "cpu-tests",
        "python_abi": "cp313", "cuda_policy": "none",
        "packages": [], "operations": {"required": ["profile", "dedupe", "redact", "export"], "optional": []},
        "note": "CPU-only SDK; validated by CI on CPU runners, which say nothing about GPU hardware.",
    },
    "molab-native-cupy": {
        "provider": "molab", "channel": "candidate", "evidence": "metadata-dry-run (emulated baseline)",
        "python_abi": "cp313", "cuda_policy": "use the managed CUDA 13 runtime; never change nvjitlink/nvcc/cuda-toolkit",
        "packages": ["cupy-cuda13x>=14.1.1,<15"],
        "operations": {"required": ["dedupe_exact_cupy"], "optional": ["jaccard_cupy"]},
        "note": "Resolves without changing any baseline package in the 2026-12-13 snapshot. Never run on a GPU.",
    },
    "molab-native-cuvs": {
        "provider": "molab", "channel": "candidate", "evidence": "metadata-dry-run (emulated baseline)",
        "python_abi": "cp313", "cuda_policy": "same as molab-native-cupy; cuVS needs the coordinated RMM/RAFT 26.6 stack",
        "packages": ["cupy-cuda13x>=14.1.1,<15", "cuvs-cu13==26.6.*"],
        "operations": {"required": ["cuvs_search"], "optional": []},
        "note": "Adds 7 packages in the dry run, changes none. Never run on a GPU. Do not mix with an arbitrary RMM.",
    },
    "full-rapids": {
        "provider": "molab", "channel": "blocked", "evidence": "metadata-dry-run (emulated baseline)",
        "python_abi": "cp313", "cuda_policy": "only an existing compatible environment; no custom environment",
        "packages": ["cudf-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "cuml-cu13", "cugraph-cu13"],
        "operations": {"required": ["filter", "profile", "aggregate", "cuml", "cugraph"], "optional": []},
        "note": "Blocked against the observed baseline (polars/pyarrow/pandas caps, torch's nvjitlink pin). "
                "Not a universal claim: re-run the dry run when the baseline or upstream metadata changes.",
    },
    # Individual RAPIDS and inference profiles. Channel/evidence come from a LIVE `pip --dry-run` on one molab snapshot (2026-12-15,
    # fingerprint 167e1a1ed8d2): a verdict about that snapshot only, never a universal claim and never GPU evidence.
    "rapids-cudf": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "none", "packages": ["cudf-cu13"],
        "operations": {"required": ["filter", "profile", "aggregate"], "optional": []},
        "note": "BLOCKED_DEPENDENCY: every cudf-cu13 release requires numba<0.65 (<0.62 before 26.4); the baseline pins numba==0.68.0.",
    },
    "rapids-cudf-polars": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "none", "packages": ["cudf-polars-cu13"],
        "operations": {"required": ["polars_gpu_engine"], "optional": []},
        "note": "BLOCKED_DEPENDENCY: every cudf-polars-cu13 release caps polars below 1.43; the baseline pins polars==2.0.0.",
    },
    "rapids-dask-cudf": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "none", "packages": ["dask-cudf-cu13"],
        "operations": {"required": ["partitioned_aggregate"], "optional": []},
        "note": "BLOCKED_DEPENDENCY: pandas<2.4 (26.6 and older) or pandas<3.0.4 (26.8+) against the baseline pandas==3.0.6.",
    },
    "rapids-cuml": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "never change the managed nvjitlink", "packages": ["cuml-cu13"],
        "operations": {"required": ["cuml_estimator"], "optional": []},
        "note": "BLOCKED_DEPENDENCY: numba<0.65 against numba==0.68.0; cuml-cu13 26.12 also needs nvidia-nvjitlink>=13.4 against the managed 13.0.88.",
    },
    "rapids-cugraph": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "none", "packages": ["cugraph-cu13"],
        "operations": {"required": ["graph_metric"], "optional": []},
        "note": "BLOCKED_DEPENDENCY: numba<0.65 against numba==0.68.0, and a pylibraft-cu13 other than the installed 26.6.0.",
    },
    "rapids-rmm": {
        "provider": "molab", "channel": "candidate", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2): ACCEPT, 0 installs",
        "python_abi": "cp313", "cuda_policy": "use the installed RMM; no allocator replacement after torch is loaded", "packages": ["rmm-cu13"],
        "operations": {"required": ["rmm_allocation"], "optional": []},
        "note": "Dry-run ACCEPT only because it is already installed (0 installs). Not GPU-validated by this profile.",
    },
    "inference-sm120-vllm": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "torch 2.11.0+cu130 and triton 3.6.0 stay as installed; nvcc 13.4 differs from the torch CUDA runtime 13.0", "packages": ["vllm==0.25.1"],
        "operations": {"required": ["load", "generate", "stream"], "optional": []},
        "note": "BLOCKED_DEPENDENCY in an incremental session: the PyPI vllm 0.25.1 closure needs 7 baseline packages changed (numba 0.68 to 0.65, llvmlite 0.50 to 0.47, setuptools 81 to 80.10.2, apache-tvm-ffi 0.1.14.post1 to 0.1.9, three nvidia-cutlass-dsl packages 4.4.2 to 4.5.2) and adds 64 packages including flashinfer. torch and triton are not changed. Needs a separate fresh environment profile.",
    },
    "rapids-inference-coexistence": {
        "provider": "molab", "channel": "blocked", "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2)",
        "python_abi": "cp313", "cuda_policy": "none", "packages": ["vllm==0.25.1", "cudf-cu13"],
        "operations": {"required": [], "optional": []},
        "note": "BLOCKED_DEPENDENCY, hard: vllm 0.25.1 requires numba==0.65.0 and every cudf-cu13 release requires numba<0.65. No single environment satisfies both; use separate profiles. CuPy and cuVS remain usable beside either.",
    },
    "rapids-cupy": {
        "provider": "molab", "channel": "candidate",
        "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2): ACCEPT, 0 installs; GPU correctness 10/10 vs NumPy in ONE incremental session",
        "python_abi": "cp313", "cuda_policy": "use the installed cupy-cuda13x; no reinstall", "packages": ["cupy-cuda13x>=14.1.1,<15"],
        "operations": {"required": ["dedupe_exact_cupy"], "optional": ["jaccard_cupy"]},
        "note": "Candidate, not validated: the run was an incremental session, not an independent fresh install.",
    },
    "rapids-cuvs": {
        "provider": "molab", "channel": "candidate",
        "evidence": "live-dry-run 2026-12-15 (snapshot 167e1a1ed8d2): ACCEPT, 0 installs; GPU correctness 10/10 vs NumPy in ONE incremental session",
        "python_abi": "cp313", "cuda_policy": "use the installed cuvs/rmm/pylibraft 26.6 stack together; do not mix an arbitrary RMM",
        "packages": ["cupy-cuda13x>=14.1.1,<15", "cuvs-cu13==26.6.*"],
        "operations": {"required": ["cuvs_search"], "optional": []},
        "note": "Candidate, not validated: one incremental session.",
    },
    "inference-sm120-vllm-atalla-owned": {
        "provider": "molab", "channel": "blocked", "evidence": "live preflight 2026-12-15 (NB28): missing cmake, ninja, make, rustc, cargo; no build attempted",
        "python_abi": "cp313", "cuda_policy": "nvcc 13.4 differs from the torch CUDA runtime 13.0; build with TORCH_CUDA_ARCH_LIST=12.0 only after a compatibility check",
        "packages": [], "operations": {"required": ["load", "generate", "stream"], "optional": []},
        "note": "BLOCKED: no Atalla-owned vLLM wheel exists and the build prerequisites are absent. Nothing here has run; inference status is INFERENCE_NOT_RUN.",
    },
    "inference-transformers-reference": {
        "provider": "molab", "channel": "experimental",
        "evidence": "NB30 2026-12-15: Qwen/Qwen2.5-0.5B-Instruct @ 7ae557604adf, bf16, 8/8 checks in ONE incremental session",
        "python_abi": "cp313", "cuda_policy": "uses the installed torch 2.11.0+cu130 and transformers; installs nothing",
        "packages": [], "operations": {"required": ["load", "generate", "stream"], "optional": []},
        "note": "REFERENCE ONLY (TRANSFORMERS_GPU_VALIDATED). It is not vLLM and never counts as VLLM_SM120_VALIDATED.",
    },
    "gpu-data-inference-combined": {
        "provider": "molab", "channel": "experimental",
        "evidence": "NB32 2026-12-15: CuPy + cuVS + Transformers reference coexisted, 5/5 checks in ONE incremental session",
        "python_abi": "cp313", "cuda_policy": "installed packages only", "packages": ["cupy-cuda13x>=14.1.1,<15", "cuvs-cu13==26.6.*"],
        "operations": {"required": ["dedupe_exact_cupy", "cuvs_search", "generate"], "optional": []},
        "note": "Covers CuPy/cuVS beside the Transformers reference. cuDF/cuML/cuGraph with vLLM stays blocked (see rapids-inference-coexistence).",
    },
    "native-sm120-experimental": {
        "provider": "molab", "channel": "experimental", "evidence": "none",
        "python_abi": "cp313", "cuda_policy": "optional native ABI; independent of the Python profiles",
        "packages": [], "operations": {"required": ["native_abi"], "optional": []},
        "note": "Needs same-binary hash proof and a real GPU run before any promotion.",
    },
}


def manifest(stable: str | None = None) -> dict:
    """`stable` may only point at a validated, hardware-backed profile (provider != "any"); none exists yet."""
    if stable is not None and (stable not in PROFILES or PROFILES[stable]["channel"] != "validated"
                               or PROFILES[stable]["provider"] == "any"):
        raise ValueError("stable must point at a hardware-validated GPU profile")
    return {"schema": PROFILES_SCHEMA, "stable": stable, "profiles": PROFILES}
