"""Which vLLM binaries the engine will load. Earlier Atalla builds (with FlashAttention) carried the same version string as the admitted
Triton-only wheel, so the version alone identifies nothing: the installed native modules are hashed and compared. Reads files only."""

import hashlib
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
