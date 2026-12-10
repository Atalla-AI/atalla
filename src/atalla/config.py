"""Runtime configuration."""

import os


def cpu_only() -> bool:
    """True when the environment forbids GPU use."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return os.environ.get("ATALLA_CPU_ONLY") == "1" or visible in {"", "-1"}
