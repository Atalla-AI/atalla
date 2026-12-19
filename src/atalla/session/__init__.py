"""Persistent GPU workspace sessions: RAPIDS objects and a vLLM model that stay resident between requests. See :mod:`atalla.session.client`."""

from .client import DEFAULT_ROOT, Answer, GpuSession, ObjectRef
from .protocol import PROTOCOL, SessionError

__all__ = ["DEFAULT_ROOT", "PROTOCOL", "Answer", "GpuSession", "ObjectRef", "SessionError"]
