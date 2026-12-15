import sys
import types

from atalla.inference import compat


def fake_torch(available=True, cc=(12, 0), cuda="13.0"):
    cuda_ns = types.SimpleNamespace(is_available=lambda: available, get_device_capability=lambda i: cc)
    return types.SimpleNamespace(cuda=cuda_ns, version=types.SimpleNamespace(cuda=cuda))


def test_measure_reads_the_device_and_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    assert compat.measure() == ((12, 0), "13.0")


def test_measure_without_a_device_is_unknown_not_a_pass(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(available=False))
    assert compat.measure() == (None, None)
    problems = compat.check(*compat.measure())["problems"]
    assert "GPU compute capability UNKNOWN" in problems and "torch CUDA runtime UNKNOWN" in problems


def test_measure_survives_a_broken_torch(monkeypatch):
    def boom(i):
        raise RuntimeError("driver")
    broken = fake_torch()
    broken.cuda.get_device_capability = boom
    monkeypatch.setitem(sys.modules, "torch", broken)
    assert compat.measure() == (None, None)


def test_engine_measures_when_the_caller_gave_nothing(monkeypatch):
    from atalla.exceptions import EngineUnavailableError
    from atalla.inference import InferenceConfig
    from atalla.inference.engine import VllmEngine

    monkeypatch.setitem(sys.modules, "torch", fake_torch(cc=(8, 9)))
    engine = VllmEngine(InferenceConfig(model_id="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"))
    try:
        engine.load()
    except EngineUnavailableError as error:
        assert "SM 8.9 is not the validated SM 12.0" in str(error)
    else:
        raise AssertionError("an SM 8.9 device must be refused")
    assert engine.sm == (8, 9)
