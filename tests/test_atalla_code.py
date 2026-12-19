"""The research reward harness: every gold cell verifies against an independent reference, and unsafe cells earn nothing. CPU only."""

import sys
import tempfile
from pathlib import Path

import pytest

from atalla.session import GpuSession

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "atalla_code"))

from handwritten import handwritten  # noqa: E402
from reward import Bench  # noqa: E402
from tasks import DOMAINS, make_split  # noqa: E402


@pytest.fixture(scope="module")
def bench():
    with tempfile.TemporaryDirectory(prefix="atc-") as folder:
        session = GpuSession.start(folder, data_backend="pandas", model_backend="mock", wait_s=60)
        try:
            yield Bench(session, Path(folder) / "tables")
        finally:
            session.shutdown()


def test_splits_use_different_schemas():
    split_of = {name: spec[0] for name, spec in DOMAINS.items()}
    for split in ("train", "val", "test"):
        assert {split_of[t["domain"]] for t in make_split(split, 40)} == {split}


def test_every_gold_cell_earns_full_reward(bench):
    tasks = make_split("train", 30) + make_split("test", 30)
    assert [t["id"] for t in tasks if bench.score(t, bench.gold(t))["reward"] != 1.0] == []


def test_wrong_and_unsafe_cells(bench):
    task = next(t for t in make_split("test", 40) if t["kind"] == "dedupe" and t["ordered"])
    raw = f'r = session.data.aggregate("{bench.ids[task["domain"]]}", metrics={{"day": "count"}})\nprint(r.rows)\n'
    assert bench.score(task, raw)["parts"]["correct"] == 0.0
    for bad in ("import os\n", "session.shutdown()\n", "print(open('x').read())\n", "print(session.__class__)\n"):
        assert bench.score(task, bad)["reward"] == 0.0
    assert bench.score(task, "r = session.data.nothing('d1-1')\n")["parts"]["api"] == 0.0


def test_an_unassigned_result_still_counts(bench):
    task = next(t for t in make_split("test", 40) if t["kind"] == "plain")
    bare = bench.gold(task).replace("r = ", "").replace("print(r.rows)\n", "")
    score = bench.score(task, bare)
    assert score["parts"]["correct"] == 1.0 and score["shown"] is False and score["parts"]["provenance"] == 0.0


def test_every_handwritten_reference_verifies(bench):
    tasks = handwritten()
    assert len(tasks) == 24 and [t["id"] for t in tasks if bench.score(t, bench.gold(t))["reward"] != 1.0] == []
