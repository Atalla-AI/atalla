"""A RAFT-Dask diagnostic never leaves the child's process group running, whatever way the child ended."""
import signal
import subprocess
import sys

import pytest

from atalla.engines import rapids_worker as rw


class Child:
    pid = 424242

    def __init__(self, code, output="STAGE comms_init\n"):
        self.returncode, self.output = code, output

    def communicate(self, timeout=None):
        return self.output, None


def run(monkeypatch, child):
    killed = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(rw.os if hasattr(rw, "os") else __import__("os"), "killpg", lambda pid, sig: killed.append((pid, sig)))
    try:
        rw.op_diag_raft_dask(None, None, None, None)
    except rw.WorkerError as error:
        return killed, error
    return killed, None


def test_a_segfaulting_child_has_its_group_killed(monkeypatch):
    killed, error = run(monkeypatch, Child(-11))
    assert (424242, signal.SIGKILL) in killed
    assert error is not None and error.code == "RAFT_DASK_COMMS_FAILED"


def test_a_successful_child_has_its_group_killed_too(monkeypatch):
    killed, error = run(monkeypatch, Child(0, 'STAGE destroy\n{"workers": 1, "comms_initialized": true, "allreduce_ok": true}\n'))
    assert (424242, signal.SIGKILL) in killed and error is None


def test_an_already_gone_group_is_not_an_error(monkeypatch):
    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: Child(-11))
    import os
    monkeypatch.setattr(os, "killpg", gone)
    with pytest.raises(rw.WorkerError) as info:
        rw.op_diag_raft_dask(None, None, None, None)
    assert info.value.code == "RAFT_DASK_COMMS_FAILED"


def test_the_child_roots_nccl_in_the_worker():
    """atalla#90: the default (scheduler) and client NCCL roots hang or segfault on molab; the documented worker placement initialises."""
    assert 'Comms(client=client, nccl_root_location="worker")' in rw.RAFT_DASK_CHILD
