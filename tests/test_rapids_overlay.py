"""The overlay folder reaches the isolated (``-I``) worker. CPU only: the "GPU library" is a stub module."""
import json
import os
import subprocess
import sys

import pytest

from atalla.engines import rapids
from atalla.exceptions import EngineUnavailableError


def test_overlay_must_be_an_absolute_existing_folder_others_cannot_write(tmp_path):
    assert rapids.checked_overlay(None) is None and rapids.checked_overlay(tmp_path) == tmp_path
    for bad in ("relative/dir", tmp_path / "missing"):
        with pytest.raises(EngineUnavailableError, match="absolute"):
            rapids.checked_overlay(bad)
    os.chmod(tmp_path, 0o775)
    with pytest.raises(EngineUnavailableError, match="writable by group or others"):
        rapids.checked_overlay(tmp_path)


def test_the_worker_imports_from_the_overlay_although_isolated_mode_ignores_pythonpath(tmp_path):
    overlay, work = tmp_path / "overlay", tmp_path / "work"
    overlay.mkdir(), work.mkdir()
    (overlay / "cupy.py").write_text("raise RuntimeError('overlay module imported')\n")
    (work / "request.json").write_text(json.dumps({"protocol": rapids.PROTOCOL, "request_id": "r", "op": "probe",
                                                   "params": {"require": ["cupy"]}, "overlay": str(overlay)}))
    subprocess.run([sys.executable, "-I", str(rapids.WORKER_PATH), str(work / "request.json"), str(work / "response.json"), str(work)],
                   check=False, capture_output=True, timeout=60)
    assert "overlay module imported" in (work / "response.json").read_text()
