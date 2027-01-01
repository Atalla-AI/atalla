import json

import pytest

import atalla
from atalla import studio
from atalla.runtime import cloud_worker



def _src_env():
    """This checkout's src first, then whatever the test interpreter already needs (its dependencies): a bare PYTHONPATH=src would hide them."""
    import os
    import pathlib
    src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH", "")]))}

def make_code() -> str:
    import base64

    def b64(b: bytes) -> str:
        return base64.urlsafe_b64encode(b).decode().rstrip("=")

    data = {"u": "u" * 28, "s": "s" * 43, "k": b64(b"\x01" * 32), "d": "https://x-default-rtdb.firebaseio.com", "a": "AIza" + "A" * 35}
    return "atalla1." + b64(json.dumps(data).encode())


@pytest.fixture
def fake(monkeypatch):
    calls = []
    monkeypatch.setattr(cloud_worker, "start", lambda c: calls.append(c) or {"state": "CONNECTED", "pid": 1})
    monkeypatch.setattr(cloud_worker, "status", lambda: {"state": "NOT_STARTED"})
    monkeypatch.setattr(cloud_worker, "stop", lambda: {"state": "STOPPED"})
    monkeypatch.delenv(studio.ENV, raising=False)
    return calls


def test_explicit_code_starts_worker_and_never_returns_the_code(fake):
    code = make_code()
    out = atalla.login(code)
    assert out == {"state": "CONNECTED", "pid": 1} and fake == [code]
    assert code not in json.dumps(out)


def test_environment_variable_is_used(fake, monkeypatch):
    code = make_code()
    monkeypatch.setenv(studio.ENV, code)
    atalla.login()
    assert fake == [code]


def test_bad_code_is_refused_before_anything_starts(fake):
    with pytest.raises(cloud_worker.CloudError):
        atalla.login("atalla1.not-valid")
    assert fake == []


def test_missing_code_explains_where_to_get_one_without_prompting_when_not_a_terminal(fake, monkeypatch):
    monkeypatch.setattr("sys.stdin", None)
    with pytest.raises(cloud_worker.CloudError, match="Settings -> Runtime"):
        atalla.login()


def test_live_session_with_a_different_code_is_refused_not_ignored(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(cloud_worker, "status", lambda: {"state": "CONNECTED", "pid": 9})
    monkeypatch.setattr(cloud_worker, "ROOT", str(tmp_path))
    with pytest.raises(cloud_worker.CloudError, match="relogin=True"):
        atalla.login(make_code())
    assert fake == []
    assert atalla.login()["pid"] == 9                       # no code: reuse the running session
    atalla.login(make_code(), relogin=True)                 # explicit replacement
    assert len(fake) == 1
    assert atalla.login(make_code())["pid"] == 9            # same session code now recognised, reused


def test_logout_and_status_delegate(fake):
    assert atalla.logout() == {"state": "STOPPED"}
    assert atalla.status() == {"state": "NOT_STARTED"}


def test_import_stays_light():
    import subprocess, sys
    out = subprocess.run([sys.executable, "-c", "import sys, atalla; print('atalla.studio' in sys.modules, 'atalla.runtime.cloud_worker' in sys.modules)"],
                         capture_output=True, text=True, env=_src_env()).stdout.split()
    assert out == ["False", "False"]
