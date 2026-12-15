"""Platform gate. Reads facts only; imports nothing heavy at module import time."""

import platform
import sys
from importlib import metadata

REQUIRED_SM = (12, 0)


def measure() -> tuple[tuple[int, int] | None, str | None]:
    """Measure the device and the torch CUDA runtime the process actually has (imports torch; initializes CUDA only on the GPU path).
    Any failure is ``(None, None)``, which ``check`` turns into a refusal: a measurement that cannot be made is never a pass."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        return tuple(torch.cuda.get_device_capability(0)), torch.version.cuda
    except Exception:  # no torch, no driver, no device: all mean "not measured"
        return None, None


def check(sm: tuple[int, int] | None = None, torch_cuda: str | None = None) -> dict:
    """Return ``{"ok": bool, "problems": [...]}``. ``sm``/``torch_cuda`` are injected by callers
    that measured them on the target GPU; unknown values are a problem, never a pass."""
    problems = []
    if sys.version_info[:2] != (3, 13):
        problems.append(f"Python 3.13 required, found {sys.version_info[0]}.{sys.version_info[1]}")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        problems.append("Linux x86_64 required")
    if sm is None:
        problems.append("GPU compute capability UNKNOWN")
    elif tuple(sm) != REQUIRED_SM:
        problems.append(f"SM {sm[0]}.{sm[1]} is not the validated SM 12.0")
    if torch_cuda is None:
        problems.append("torch CUDA runtime UNKNOWN")
    for name in ("vllm", "torch"):
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} not installed")
    return {"ok": not problems, "problems": problems}
