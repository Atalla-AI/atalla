"""Atalla: AI data engineering. Importing this never loads a GPU library."""

from .builder import Pipeline
from .datasets.ingestion import Dataset
from .exceptions import AtallaError

__version__ = "0.1.0a20"
__all__ = ["Dataset", "Pipeline", "AtallaError", "__version__", "login", "logout", "status", "init", "pairing"]


def __getattr__(name: str):   # keep `import atalla` light: the Studio helpers load on first use
    if name == "pairing":
        import importlib

        return importlib.import_module(".pairing", __name__)
    if name == "init":
        from .tracking import init

        return init
    if name in ("login", "logout", "status"):
        from . import studio

        return getattr(studio, name)
    raise AttributeError(f"module 'atalla' has no attribute {name!r}")
