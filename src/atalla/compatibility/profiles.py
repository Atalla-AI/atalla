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
