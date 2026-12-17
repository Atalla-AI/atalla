"""Dec 17: new RAPIDS worker operations (allowlist parity, bounds, determinism) and the Qwen3.5-4B allowlist entry. CPU only."""
import hashlib

import pytest

from atalla.engines import rapids, rapids_worker as worker
from atalla.exceptions import EngineUnavailableError
from atalla.inference import models
from atalla.inference.config import InferenceConfig

NEW_OPERATIONS = {"diag_cupy_reduce", "diag_pylibraft", "diag_cuvs_distance", "diag_nvforest", "diag_raft_dask", "diag_cucim", "analytics_synthetic"}


def test_every_worker_operation_is_known_to_the_sdk_and_has_a_handler():
    assert NEW_OPERATIONS <= set(worker.OPERATIONS) <= set(rapids.OPERATIONS)
    assert set(worker.OPERATIONS) == set(worker.HANDLERS)


def test_preload_runs_before_the_native_libraries_that_need_it():
    assert {"diag_pylibraft", "diag_cuvs_distance", "diag_nvforest", "diag_raft_dask", "diag_cucim"} <= set(worker.PRELOAD_FIRST)


def test_synthetic_transactions_are_deterministic_and_bounded():
    a = worker.synthetic_transactions(5_000, 42)
    b = worker.synthetic_transactions(5_000, 42)
    c = worker.synthetic_transactions(5_000, 43)
    digest = lambda t: hashlib.sha256(b"".join(x.tobytes() for x in t)).hexdigest()
    assert digest(a) == digest(b) != digest(c)
    region, day, amount = a
    assert region.min() >= 0 and region.max() <= 3 and day.min() >= 1 and day.max() <= 30 and amount.min() >= 100 and amount.max() < 100_000
    assert amount.dtype.kind == "i"   # exact integer cents, never floats
    for rows, seed in ((999, 1), (worker.MAX_SYNTHETIC_ROWS + 1, 1), (5_000, -1), (5_000, 2**31)):
        with pytest.raises(worker.WorkerError):
            worker.synthetic_transactions(rows, seed)


def test_extra_overlays_must_be_absolute_existing_and_not_group_writable(tmp_path):
    good = tmp_path / "ok"
    good.mkdir(mode=0o755)
    assert rapids.checked_overlay(good) == good
    with pytest.raises(EngineUnavailableError):
        rapids.checked_overlay("relative/path")
    loose = tmp_path / "loose"
    loose.mkdir()
    loose.chmod(0o777)
    with pytest.raises(EngineUnavailableError):
        rapids.checked_overlay(loose)
    assert rapids.RapidsWorker(python="/usr/bin/python3", extra_overlays=(good,)).extra_overlays == (good,)


def test_qwen35_is_allowlisted_at_the_pinned_commit_and_is_not_yet_validated():
    model = "Qwen/Qwen3.5-4B"
    assert model in models.allowed_models()
    revision = models.pinned_revision(model)
    assert revision == "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97"
    InferenceConfig(model_id=model, revision=revision, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.45)   # accepted by the schema
    info = models.model_info(model, revision)
    assert info.license == "apache-2.0" and info.validated_backends == ("vllm",)   # 2026-12-18: VllmEngine evidence from the installed a15 wheel
    assert models.engine_args(model) == {"language_model_only": True}
    assert models.chat_template_kwargs(model) == {"enable_thinking": False}


def test_other_models_get_no_extra_engine_arguments():
    other = "Qwen/Qwen2.5-0.5B-Instruct"
    assert models.engine_args(other) == {} and models.chat_template_kwargs(other) == {}


def test_a_branch_name_or_other_revision_is_refused_for_qwen35():
    with pytest.raises(ValueError):
        InferenceConfig(model_id="Qwen/Qwen3.5-4B", revision="main")
