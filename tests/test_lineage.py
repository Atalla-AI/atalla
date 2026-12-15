import copy

import pytest

from atalla import lineage
from atalla.compatibility import inventory
from atalla.exceptions import AtallaError

SPEC = {"pipeline_id": "p1", "nodes": []}
REV = "a" * 40


def env(**versions):
    return inventory.seal(inventory.snapshot_from_versions({"polars": "1.0", "numpy": "2.0", **versions}, source="emulated", python="3.13.11"))


def test_seal_verify_and_tamper_detection():
    m = lineage.build("p1", 3, SPEC, env(), model={"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": REV}, artifacts=[{"path": "o.parquet", "sha256": "b" * 64}])
    assert lineage.verify(m) == []
    for edit in (lambda x: x["pipeline"].__setitem__("revision", 9), lambda x: x["environment"]["versions"].__setitem__("numpy", "9")):
        t = copy.deepcopy(m); edit(t)
        assert lineage.verify(t)
        with pytest.raises(AtallaError):
            lineage.diff(m, t)


@pytest.mark.parametrize("model", [{"revision": "main"}, {"revision": "abc123"}, {"revision": "A" * 40}, {}])
def test_mutable_model_refs_are_refused(model):
    with pytest.raises(AtallaError):
        lineage.build("p1", 1, SPEC, env(), model=model)


def test_inputs_without_hashes_are_refused():
    with pytest.raises(AtallaError):
        lineage.build("p1", 1, SPEC, env(), artifacts=[{"path": "x"}])
    with pytest.raises(AtallaError):
        lineage.build("p1", 1, SPEC, env(), notebook={"name": "09"})


def test_diff_separates_spec_environment_and_model():
    a = lineage.build("p1", 1, SPEC, env())
    b = lineage.build("p1", 2, {**SPEC, "validation_rules": []}, env(polars="2.0"), model={"repo": "r", "revision": REV}, parent=a["manifest_sha256"])
    d = lineage.diff(a, b)
    assert d["pipeline_spec_changed"] and d["model_changed"] and d["environment"]["changed"] == [("polars", "1.0", "2.0")]
    assert not lineage.diff(a, a)["pipeline_spec_changed"]


def test_restore_plan_never_changes_packages_and_reports_drift():
    old = lineage.build("p1", 1, SPEC, env())
    plan = lineage.restore_plan(old, env(polars="2.0"))
    assert plan["action"] == "save_spec_as_new_revision" and plan["package_changes"] == []
    assert plan["environment_conflict"] and plan["environment_drift"]["different"] == [("polars", "1.0", "2.0")]
    assert not lineage.restore_plan(old, env())["environment_conflict"]
    bad = copy.deepcopy(old); bad["pipeline"]["revision"] = 5
    with pytest.raises(AtallaError):
        lineage.restore_plan(bad, env())
