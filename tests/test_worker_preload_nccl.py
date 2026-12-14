"""CPU-only (simulation): preload_nccl against fake distribution metadata and a stand-in library; no GPU, no NCCL."""
import ctypes
import importlib.metadata as metadata
import importlib.util
import pathlib

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "src/atalla/engines/rapids_worker.py"
spec = importlib.util.spec_from_file_location("rapids_worker_under_test", SOURCE)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class Entry:
    def __init__(self, path):
        self.name, self._path = path.name, path

    def locate(self):
        return self._path


def test_not_installed(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "files", missing)
    assert worker.preload_nccl()["loaded"] is None


def test_loads_by_absolute_path(monkeypatch, tmp_path):
    lib = tmp_path / "libnccl.so.2"
    lib.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(metadata, "files", lambda name: [Entry(lib)])
    monkeypatch.setattr(ctypes, "CDLL", lambda path, mode=0: calls.append((path, mode)))
    result = worker.preload_nccl()
    assert result["loaded"] == "libnccl.so.2" and calls == [(str(lib), ctypes.RTLD_GLOBAL)]


def test_load_error_is_diagnostic_not_fatal(monkeypatch, tmp_path):
    lib = tmp_path / "libnccl.so.2"
    lib.write_bytes(b"x")

    def fail(path, mode=0):
        raise OSError("bad ELF")

    monkeypatch.setattr(metadata, "files", lambda name: [Entry(lib)])
    monkeypatch.setattr(ctypes, "CDLL", fail)
    assert "bad ELF" in worker.preload_nccl()["error"]


def test_worker_environment_forwards_platform_library_path_unchanged(monkeypatch):
    """Simulation: the worker keeps the platform's own LD_LIBRARY_PATH and nothing else of the parent's environment (found on a real GPU)."""
    from atalla.engines import rapids

    monkeypatch.setenv("LD_LIBRARY_PATH", "/platform/nvidia/cu13/lib:")
    monkeypatch.setenv("SECRET_TOKEN", "must-not-pass")
    env = rapids.RapidsWorker()._environment()
    assert env["LD_LIBRARY_PATH"] == "/platform/nvidia/cu13/lib:" and "SECRET_TOKEN" not in env
