"""CPU-only (simulation): preload_nvidia_libs against fake distribution metadata and stand-in libraries; no GPU, no NVIDIA wheels."""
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


def test_nothing_installed_is_reported_not_fatal(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "files", missing)
    result = worker.preload_nvidia_libs()
    assert result["loaded"] == [] and "nvidia-nccl-cu13" in result["missing"]


def test_loads_in_dependency_order_by_absolute_path(monkeypatch, tmp_path):
    libs = {}
    for name in ("libnvrtc.so.13", "libnvrtc-builtins.so.13", "libnvJitLink.so.13", "libcublasLt.so.13", "libcublas.so.13", "libcusparse.so.12", "libcusolver.so.12", "libcurand.so.10", "libnccl.so.2"):
        (tmp_path / name).write_bytes(b"x")
        libs[name] = tmp_path / name
    monkeypatch.setattr(metadata, "files", lambda name: [Entry(p) for p in libs.values()])
    calls = []
    monkeypatch.setattr(ctypes, "CDLL", lambda path, mode=0: calls.append((pathlib.Path(path).name, mode)))
    result = worker.preload_nvidia_libs()
    order = [name for name, _ in calls]
    assert order.index("libnvJitLink.so.13") < order.index("libcusparse.so.12") and order.index("libcublasLt.so.13") < order.index("libcublas.so.13")
    assert all(mode == ctypes.RTLD_GLOBAL for _, mode in calls) and len(result["loaded"]) == 9 and not result["errors"]


def test_load_error_is_diagnostic_not_fatal(monkeypatch, tmp_path):
    lib = tmp_path / "libnccl.so.2"
    lib.write_bytes(b"x")

    def fail(path, mode=0):
        raise OSError("bad ELF")

    monkeypatch.setattr(metadata, "files", lambda name: [Entry(lib)])
    monkeypatch.setattr(ctypes, "CDLL", fail)
    assert any("bad ELF" in e for e in worker.preload_nvidia_libs()["errors"])
