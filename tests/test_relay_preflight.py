"""A replacement relay must be able to start before the running one is stopped; the failing module is named; the backend is never swapped silently."""
import base64
import json

import pytest

pytest.importorskip("cryptography")

from atalla import studio  # noqa: E402
from atalla.runtime import cloud_worker as cw  # noqa: E402
from tests.test_cloud_worker import code  # noqa: E402


def broken_overlay(tmp_path, monkeypatch):
    """A pydantic_core whose compiled extension is missing: exactly the failure seen on molab."""
    pkg = tmp_path / "pydantic_core"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from ._pydantic_core import __version__\n")
    import os
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))


def test_a_healthy_environment_passes_for_both_backends():
    assert cw.preflight("legacy")["ok"]
    result = cw.preflight("asgi")
    assert result["ok"] or result["module"] in cw._PROBE["asgi"]   # this machine may lack the runtime-api extra: then it is named, not hidden


def test_a_missing_native_extension_is_named(tmp_path, monkeypatch):
    broken_overlay(tmp_path, monkeypatch)
    result = cw.preflight("asgi")
    assert not result["ok"] and result["module"] in ("pydantic_core", "pydantic"), result
    assert not cw.preflight("legacy")["ok"]       # the SDK itself imports pydantic, so no backend can start behind a shadowing overlay: say so, do not mask it


def test_unknown_backend_is_refused():
    assert not cw.preflight("fast")["ok"]


def test_start_leaves_the_running_worker_alone_when_the_preflight_fails(tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setattr(cw, "stop", lambda: stopped.append(1) or {"state": "STOPPED"})
    monkeypatch.setattr(cw, "preflight", lambda backend, timeout=60.0: {"ok": False, "backend": backend, "module": "pydantic_core._pydantic_core",
                                                                        "error": "ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'"})
    state = cw.start(code(), backend="asgi")
    assert state["state"] == "FAILED" and "pydantic_core._pydantic_core" in state["detail"] and "untouched" in state["detail"]
    assert stopped == []


def test_login_reports_a_failed_preflight_and_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "ROOT", str(tmp_path))
    monkeypatch.setattr(cw, "status", lambda: {"state": "STOPPED"})
    monkeypatch.setattr(cw, "preflight", lambda backend, timeout=60.0: {"ok": False, "backend": backend, "module": "fastapi", "error": "ModuleNotFoundError"})
    out = studio.login(code(), backend="asgi")
    assert out["state"] == "FAILED" and not (tmp_path / "login.fp").exists()
    assert "k" * 20 not in json.dumps(out)


def test_the_state_file_says_which_source_and_backend_are_running(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "ROOT", str(tmp_path))
    monkeypatch.setenv("ATALLA_RUNTIME_SERVER", "asgi")
    cw._write_state(state="CONNECTED")
    state = cw.status()
    assert state["backend"] == "asgi" and state["source"].endswith("atalla") and state["sdk"] and state["python"]
