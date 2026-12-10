"""Workspace confinement for every user-supplied path."""

from pathlib import Path

from ..exceptions import SecurityError


def resolve_within(root: str | Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` (following symlinks) and require it to stay in ``root``."""
    base = Path(root).resolve()
    path = Path(candidate)
    if not path.is_absolute():
        path = base / path
    real = path.resolve()
    if real != base and base not in real.parents:
        raise SecurityError(f"path {str(candidate)!r} is outside the workspace")
    return real
