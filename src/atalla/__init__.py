"""Atalla: local-first AI data engineering. Importing this never loads a GPU library."""

from .builder import Pipeline
from .datasets.ingestion import Dataset
from .exceptions import AtallaError

__version__ = "0.1.0a12"
__all__ = ["Dataset", "Pipeline", "AtallaError", "__version__"]
