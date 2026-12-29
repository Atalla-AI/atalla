"""The molab GPU environment installer's states, the job gate, pairing reload, doctor and disconnects. CPU only, no network, no GPU."""
import fcntl
import json
import socket
import subprocess
import sys
import threading
import time

import pytest

from atalla.runtime import molab_agent as agent, molab_bridge as B, molab_setup as S
from atalla.runtime.api import create_server


def overlay_with(path, marker, packages=S.REQUIRED, compiled=True):
    for name in packages:
        info = path / f"{name.replace('-', '_')}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (path / S.MARKER).write_text(marker)
    if compiled:
        (path / "libx").mkdir()
        (path / "libx" / "libx.so.1").write_bytes(b"\x7fELF")
    return str(path)


def test_a_folder_restored_without_its_compiled_libraries_is_not_ready(tmp_path):
    state = S.status(overlay_with(tmp_path / "py_only", S.lock_sha256(), compiled=False), tmp_path / "root")
    assert state["state"] == "UNTRUSTED" and ".so" in state["detail"]


def test_the_shipped_lock_is_the_qualified_one():
    assert S.lock_sha256() == "8c411d35ee265c0349babc286039831f79ff09a6769f7dba8c0af9680481d4fe"
    assert S.LOCK.read_text().count("--hash=sha256:") == 98


def test_ready_needs_the_marker_and_the_packages(tmp_path):
    root = tmp_path / "root"
    assert S.status(str(tmp_path / "none"), root)["state"] == "NOT_INSTALLED"
    assert S.status(overlay_with(tmp_path / "good", S.lock_sha256()), root)["state"] == "READY"
    assert S.status(overlay_with(tmp_path / "other", "0" * 64), root)["state"] == "UNTRUSTED"
    assert S.status(overlay_with(tmp_path / "half", S.lock_sha256(), S.REQUIRED[:2]), root)["state"] == "UNTRUSTED"


def test_an_untrusted_folder_is_never_overwritten(tmp_path):
    folder = overlay_with(tmp_path / "other", "0" * 64)
    assert S.start(folder, tmp_path / "root", command=["false"])["started"] is False


def test_only_one_installer_runs_and_it_can_be_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "MIN_FREE_GIB", 0)
    root, target = tmp_path / "root", str(tmp_path / "overlay")
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert S.start(target, root, command=sleeper)["started"] is True
    assert S.status(target, root)["state"] == "INSTALLING"
    assert S.start(target, root, command=sleeper)["started"] is False
    assert S.cancel(root)["cancelled"] is True
    for _ in range(50):
        if S.status(target, root)["state"] != "INSTALLING":
            break
        time.sleep(0.1)
    assert S.status(target, root)["state"] == "FAILED"


def test_a_dead_installer_is_reported_as_interrupted(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "state.json").write_text(json.dumps({"state": "RUNNING"}))
    (root / "install.lock").touch()
    assert S.status(str(tmp_path / "overlay"), root)["state"] == "INTERRUPTED"


def test_a_failed_attempt_publishes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "9.0\n", ""))
    root, target = tmp_path / "root", tmp_path / "overlay"
    root.mkdir()
    assert S.run(str(target), root) == 1
    assert not target.exists() and S.status(str(target), root)["state"] == "FAILED"


def test_a_job_is_refused_until_the_environment_is_ready(monkeypatch):
    monkeypatch.setattr(agent, "_setup_status", lambda params: {"state": "INSTALLING"})
    monkeypatch.setattr(agent, "_running_job", lambda: None)
    answer = agent.job_start({"kind": "analytics", "rows": 10_000, "seed": 1})
    assert answer["accepted"] is False and answer["reason"] == "GPU_ENVIRONMENT_NOT_READY"


def session(number):
    return B.PairSession(url=f"https://sb-{number}.molab.run", notebook="nb-abcdef", token_file="/nonexistent")


def test_a_new_pairing_is_used_without_a_restart_and_an_ended_sandbox_says_so():
    seen = []

    def gone(argv, **kwargs):
        seen.append(argv[argv.index("--url") + 1])
        return subprocess.CompletedProcess(argv, 1, "", "HTTP 410 Gone")
    numbers = iter(["second", "third"])
    transport = B.PairTransport(session("first"), runner=gone, reload=lambda: session(next(numbers)))
    for _ in range(2):
        with pytest.raises(B.BridgeError, match="sandbox has ended"):
            transport.call("chat_status")
    assert seen == ["https://sb-second.molab.run", "https://sb-third.molab.run"]


def test_a_disconnected_browser_causes_no_second_error(tmp_path, capfd):
    server, guard = create_server(tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        for _ in range(5):
            client = socket.create_connection(("127.0.0.1", port))
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")   # close with a reset
            client.sendall(f"GET /api/capabilities HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {guard.token}\r\n\r\n".encode())
            client.close()
        time.sleep(1)
    finally:
        server.shutdown()
        server.server_close()
    printed = capfd.readouterr().err
    assert "BrokenPipe" not in printed and "Traceback" not in printed


def test_doctor_names_the_missing_link(tmp_path):
    from atalla.runtime.doctor import diagnose

    found = {item["check"]: item for item in diagnose(1, tmp_path / "absent")}
    assert not found["runtime"]["ok"] and not found["pairing"]["ok"]


def test_the_cucim_addon_is_optional_pinned_and_added_to_a_ready_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "CUCIM", str(tmp_path / "cucim"))
    monkeypatch.setattr(S, "MIN_FREE_GIB", 0)
    ready, root = overlay_with(tmp_path / "good", S.lock_sha256()), tmp_path / "root"
    assert S.CUCIM_LOCK.read_text().count("--hash=sha256:") == 1
    assert S.status(ready, root) | {"state": "READY", "extras": []} == S.status(ready, root)
    assert S.start(ready, root, command=[sys.executable, "-c", "pass"])["started"] is True   # only the add-on; main stays READY
    assert not (root / "state.json").exists()
    (tmp_path / "cucim").mkdir()
    (tmp_path / "cucim" / S.MARKER).write_text("0" * 64)
    assert S.status(ready, root)["extras"] == []                                             # wrong marker: not used
    (tmp_path / "cucim" / S.MARKER).write_text(S.hashlib.sha256(S.CUCIM_LOCK.read_bytes()).hexdigest())
    assert S.status(ready, root)["extras"] == [str(tmp_path / "cucim")]
    time.sleep(1)
    assert S.start(ready, root, command=["false"])["started"] is False


def test_the_installer_does_not_inherit_pythonpath(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/overlay")
    seen = {}
    real = subprocess.Popen

    def spy(cmd, **kw):
        seen["env"] = kw.get("env")
        return real([sys.executable, "-c", "pass"], **{k: v for k, v in kw.items() if k != "env"})
    monkeypatch.setattr(subprocess, "Popen", spy)
    S.start(str(tmp_path / "ov"), tmp_path / "root")
    assert seen["env"] is not None and "PYTHONPATH" not in seen["env"]
