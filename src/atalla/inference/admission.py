"""Which vLLM binaries the engine will load. Earlier Atalla builds (with FlashAttention) carried the same version string as the admitted
Triton-only wheel, so the version alone identifies nothing: the installed native modules are hashed and compared. Reads files only."""

import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
from importlib import metadata

# recipe revision 6 (Triton attention only), GitHub Actions run 49724793067; GPU qualified on SM 12.0 on 2026-12-16
ADMITTED = {
    "version": "0.25.1+atalla.sm120.1",
    "recipe_revision": 6,
    "wheel_sha256": "824cfaf48f1c9f31c690525067b00fb0b05b3f35d166ff136ee239c1c863dcc9",
    "native": {
        "vllm/_C_stable_libtorch.abi3.so": "6f5d27d923b71c01b906f80fa9ff4574358836a27a1cdfdc3f3195e3a06f062f",
        "vllm/_moe_C_stable_libtorch.abi3.so": "cdd2429fa229645e3b42fcc14b8ba902177e2ab548dd7df57c0f0555b4f07e89",
        "vllm/_qutlass_C.abi3.so": "03732324899af9e2b2b995a15f7dbef5c795cc5c50bd74bc3428039f50189806",
        "vllm/_rust_tool_parser.abi3.so": "cc1ad8157d9a9517ab4b15d72c6618bd18600525fcfe40d45234cb081506d13e",
        "vllm/cumem_allocator.abi3.so": "03bc7073787bc898b9e609b45b7fe2bc8d7b7ba5985de79a2a5f5020b050c320",
        "vllm/fs_io_C.abi3.so": "88d718856b224a0be29d3ac67b60ac3de2a1ad2a7d72e0806a547613110c181a",
        "vllm/spinloop.abi3.so": "19dc223867bc8dbf981dd600a10289c17dce63de398f342b05fa8cea0c197888",
    },
}


def check() -> list[str]:
    """Problems with the installed vLLM; an empty list means its native modules are exactly the admitted ones."""
    try:
        dist = metadata.distribution("vllm")
    except metadata.PackageNotFoundError:
        return ["vllm not installed"]
    if dist.version != ADMITTED["version"]:
        return [f"vllm {dist.version} is not the admitted build {ADMITTED['version']}"]
    shipped = {str(f) for f in dist.files or [] if str(f).endswith(".so")}
    expected = ADMITTED["native"]
    problems = [f"native module not in the admitted build: {n}" for n in sorted(shipped - set(expected))]
    for name, digest in expected.items():
        path = dist.locate_file(name)
        try:
            with open(path, "rb") as handle:
                found = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError:
            problems.append(f"native module missing: {name}")
            continue
        if found != digest:
            problems.append(f"native module differs from the admitted build: {name}")
    return problems


# --- installed-stack report: what is really on the import path, verified from files (nothing heavy is imported) ---------------------------------

STACK = ("atalla-ai", "marimo", "torch", "triton", "vllm", "transformers", "numpy", "numba",
         "cupy-cuda13x", "cudf-cu13", "rmm-cu13", "cuvs-cu13", "cuml-cu13", "cugraph-cu13", "nvidia-cuda-runtime")
VERIFIED = ("atalla-ai", "vllm")          # every RECORD hash of these is recomputed
ORIGINS = {"atalla-ai": "atalla", "vllm": "vllm", "torch": "torch", "triton": "triton"}


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def copies(paths: list[str] | None = None) -> dict[str, list[dict]]:
    """Every installed copy of every distribution, in import-path order (the first one wins)."""
    found: dict[str, list[dict]] = {}
    seen = set()
    for dist in metadata.distributions(path=sys.path if paths is None else paths):
        location = os.path.realpath(str(dist.locate_file("")))
        name = _canonical(dist.metadata["Name"] or "")
        if name and (name, location) not in seen:
            seen.add((name, location))
            found.setdefault(name, []).append({"version": dist.version, "location": location})
    return found


def verify_record(name: str) -> dict:
    """Recompute every hashed RECORD entry of one installed distribution."""
    dist = metadata.distribution(name)
    checked, bad = 0, []
    for entry in dist.files or []:
        if entry.hash is None:
            continue
        checked += 1
        try:
            with open(dist.locate_file(entry), "rb") as handle:
                digest = base64.urlsafe_b64encode(hashlib.file_digest(handle, entry.hash.mode).digest()).rstrip(b"=").decode()
        except (OSError, ValueError):
            digest = None
        if digest != entry.hash.value:
            bad.append(str(entry))
    return {"checked": checked, "mismatched": bad}


def report(paths: list[str] | None = None) -> dict:
    """Versions, shadowed copies, RECORD verification, import origins and the vLLM native-module verdict."""
    installed = copies(paths)
    origins = {}
    for name, module in ORIGINS.items():
        spec = importlib.util.find_spec(module)
        if spec and spec.origin and name in installed:
            origins[module] = {"origin": spec.origin,
                               "matches_first_copy": os.path.realpath(spec.origin).startswith(installed[name][0]["location"] + os.sep)}
    return {"schema": "atalla.stack-report/1",
            "versions": {n: installed[n][0]["version"] for n in STACK if n in installed},
            "shadowed": {n: c for n, c in sorted(installed.items()) if len(c) > 1},
            "record": {n: verify_record(n) for n in VERIFIED if n in installed},
            "origins": origins,
            "vllm_problems": check()}


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, sort_keys=True))
