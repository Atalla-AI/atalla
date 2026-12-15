import pytest

from atalla.exceptions import EngineUnavailableError
from atalla.inference import engine as engine_module
from atalla.inference.engine import FakeInferenceEngine, VllmEngine, create_chat_engine


def test_none_and_unset_mean_no_engine():
    assert create_chat_engine(None) is None and create_chat_engine("none") is None


def test_mock_is_the_fake_engine_and_never_the_real_one():
    assert isinstance(create_chat_engine("mock"), FakeInferenceEngine)


def test_unknown_kind_is_refused_not_defaulted():
    with pytest.raises(EngineUnavailableError):
        create_chat_engine("sglang")


def test_vllm_with_a_model_off_the_allowlist_is_refused():
    with pytest.raises(EngineUnavailableError):
        create_chat_engine("vllm", "someone/else-7b")


def test_vllm_builds_the_real_engine_for_the_pinned_revision_without_loading(monkeypatch):
    engine = create_chat_engine("vllm", load=False)
    assert isinstance(engine, VllmEngine) and engine.config.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert engine.health().state == "OFFLINE"


def test_vllm_load_refusal_is_raised_never_replaced_by_the_mock(monkeypatch):
    def refuse(self):
        raise EngineUnavailableError("inference refused: GPU compute capability UNKNOWN")
    monkeypatch.setattr(engine_module.VllmEngine, "load", refuse)
    with pytest.raises(EngineUnavailableError, match="refused"):
        create_chat_engine("vllm")
