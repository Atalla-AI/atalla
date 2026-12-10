import subprocess

from atalla import capabilities


def test_cpu_only_never_queries_the_gpu(monkeypatch):
    monkeypatch.setenv("ATALLA_CPU_ONLY", "1")
    monkeypatch.setattr(capabilities.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    probe = capabilities.probe_gpu("cudf", smoke_test=True)
    assert (probe.status, probe.gpu_available) == ("DISABLED", None)


def test_device_fields_come_from_nvidia_smi(monkeypatch):
    done = subprocess.CompletedProcess([], 0, stdout="595.71.05, 12.0\n")
    monkeypatch.setattr(capabilities.subprocess, "run", lambda *a, **k: done)
    assert capabilities._device() == {
        "gpu_available": True, "driver_version": "595.71.05", "compute_capability": "12.0"}


def test_missing_driver_means_no_gpu(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(capabilities.subprocess, "run", missing)
    assert capabilities._device() == {"gpu_available": False}
