import json

import polars as pl
import pytest

from atalla import Dataset, Pipeline
from atalla.artifacts.manifest import sha256_file, verify_manifest
from atalla.core import contracts, executor, graph
from atalla.exceptions import ExecutionError, PipelineValidationError, SecurityError
from conftest import ROOT, lines, spec_for


def test_end_to_end_with_audit_trail(tickets):
    result = (
        Pipeline().load(Dataset.from_csv(tickets / "t.csv"))
        .profile().remove_duplicates().normalize_text().redact_pii()
        .validate([{"column": "reply", "rule": "not_blank"}])
        .export("out/clean.parquet").execute()
    )
    out = pl.read_parquet(tickets / "out/clean.parquet")
    assert out.height == 3 and result["original_rows"] == 5
    assert out["message"][0] == "Mail me at [EMAIL] now"
    assert "[CREDIT_CARD]" in out["message"][1]
    assert not [c for c in out.columns if c.startswith("__")]
    assert result["duplicates_removed"] == 1 and result["rejected_total"] == 2
    manifest = tickets / result["manifest"]
    rejected = lines(manifest.parent / "rejections.jsonl")
    assert {r["reason"] for r in rejected} == {"exact_duplicate", "rule:reply not_blank"}
    assert {r["row_id"] for r in rejected} == {1, 3}
    assert verify_manifest(manifest, tickets) == []
    stored = json.loads(manifest.read_text())["artifacts"]
    export = next(a for a in stored if a["kind"] == "dataset")
    assert export["sha256"] == sha256_file(tickets / "out/clean.parquet")
    assert "AI readiness report" in (manifest.parent / "report.md").read_text()
    (tickets / "out/clean.parquet").write_bytes(b"changed")
    assert verify_manifest(manifest, tickets) == ["checksum mismatch: out/clean.parquet"]


@pytest.mark.parametrize("suffix", ["jsonl", "parquet", "arrow"])
def test_formats_round_trip(tmp_path, suffix):
    frame = pl.DataFrame({"a": [1, 2, None], "b": ["x", None, "z"], "c": [1.5, float("nan"), float("inf")]})
    path = tmp_path / f"f.{suffix}"
    {"jsonl": frame.write_ndjson, "parquet": frame.write_parquet, "arrow": frame.write_ipc}[suffix](path)
    assert Dataset.from_file(path).to_polars().height == 3
    assert Dataset.from_arrow(frame.to_arrow()).to_polars().equals(frame)


def test_filter_join_aggregate_sql(tickets):
    (tickets / "g.csv").write_text("group,team\na,red\nb,blue\n")
    spec = {
        "pipeline_id": "j",
        "datasets": [{"id": "t", "path": "t.csv"}, {"id": "g", "path": "g.csv"}],
        "nodes": [
            {"id": "t", "op": "load", "params": {"dataset": "t"}},
            {"id": "g", "op": "load", "params": {"dataset": "g"}},
            {"id": "f", "op": "filter", "params": {"column": "score", "op": "lt", "value": 100}},
            {"id": "j", "op": "join", "params": {"on": ["group"], "how": "left"}},
            {"id": "a", "op": "aggregate", "params": {"group_by": ["team"], "aggregations": [
                {"function": "count"}, {"function": "sum", "column": "score"}]}},
            {"id": "s", "op": "sql", "params": {"query": "select * from input order by team"}},
            {"id": "e", "op": "export", "params": {"path": "a.csv"}},
        ],
        "edges": [{"source": "t", "target": "f"}, {"source": "f", "target": "j", "target_port": "left"},
                  {"source": "g", "target": "j", "target_port": "right"},
                  {"source": "j", "target": "a"}, {"source": "a", "target": "s"},
                  {"source": "s", "target": "e"}],
    }
    result = executor.execute(spec, tickets)
    assert pl.read_csv(tickets / "a.csv").rows() == [("blue", 1, 2), ("red", 2, 10)]
    assert result["rejected_by_reason"] == {"filter:score lt": 2}


def test_union_and_measured_volumes(tickets):
    spec = spec_for(("t", "count_tokens", {"column": "message"}), ("s", "split", {"seed": 1}),
                    ("e", "export", {"path": "u.parquet"}))
    spec["datasets"].append({"id": "more", "path": "t.csv"})
    spec["nodes"] += [{"id": "m", "op": "load", "params": {"dataset": "more"}}, {"id": "u", "op": "union"}]
    spec["edges"] = [{"source": "load", "target": "u", "target_port": "left"},
                     {"source": "m", "target": "u", "target_port": "right"},
                     {"source": "u", "target": "t"}, {"source": "t", "target": "s"},
                     {"source": "s", "target": "e"}]
    result = executor.execute(spec, tickets)
    assert result["final_rows"] == 10
    links = result["flow"]["links"]
    tokens = next(x for x in links if x["source"] == "t")["tokens"]
    assert tokens == sum(x["tokens"] for x in links if x["target"].startswith("split:"))
    assert all(x["bytes"] > 0 for x in links if not x["target"].startswith("split:"))


@pytest.mark.parametrize("change, message", [
    (lambda s: s["edges"].append({"source": "b", "target": "a"}), "needs exactly one connection"),
    (lambda s: s["nodes"].append({"id": "a", "op": "profile"}), "duplicate node id"),
    (lambda s: s["nodes"][2].update(op="shell"), "unsupported operation"),
    (lambda s: s["edges"].pop(), "has 0"),
    (lambda s: s["nodes"][2].update(params={"surprise": 1}), "Extra inputs"),
])
def test_invalid_graphs(change, message):
    spec = spec_for(("a", "profile", {}), ("b", "profile", {}))
    change(spec)
    with pytest.raises(PipelineValidationError, match=message):
        graph.validate(graph.parse(spec))


def test_cycle_rejected_and_order_is_deterministic():
    spec = spec_for(("a", "profile", {}), ("b", "profile", {}))
    spec["edges"] = [{"source": "b", "target": "a"}, {"source": "a", "target": "b"}]
    with pytest.raises(PipelineValidationError, match="cycle"):
        graph.validate(graph.parse(spec))
    ok = spec_for(("a", "profile", {}))
    ok["nodes"].reverse()
    assert graph.validate(graph.parse(ok)) == ["load", "a"]
    parsed = graph.parse(ok)
    assert graph.parse(json.loads(parsed.model_dump_json())) == parsed


@pytest.mark.parametrize("path", ["/etc/x.parquet", "../x.parquet", "a/../../x.parquet"])
def test_export_cannot_leave_workspace(path):
    with pytest.raises(PipelineValidationError, match="inside the workspace"):
        graph.validate(graph.parse(spec_for(("e", "export", {"path": path}))))


def test_symlink_escape_and_input_traversal(tickets, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (tickets / "link").symlink_to(outside)
    with pytest.raises(ExecutionError, match="outside the workspace"):
        executor.execute(spec_for(("e", "export", {"path": "link/x.parquet"})), tickets)
    with pytest.raises(ExecutionError, match="outside the workspace"):
        executor.execute(spec_for(path="../../etc/hostname"), tickets)
    assert not list(outside.iterdir())


def test_no_overwrite_and_hash_pinning(tickets):
    spec = spec_for(("e", "export", {"path": "t.csv"}))
    with pytest.raises(ExecutionError, match="already exists"):
        executor.execute(spec, tickets)
    spec = spec_for()
    spec["datasets"][0]["content_sha256"] = "0" * 64
    with pytest.raises(ExecutionError, match="content hash"):
        executor.execute(spec, tickets)


def test_gpu_request_never_silently_falls_back(tickets):
    spec = spec_for(("d", "dedupe_exact", {}), engine={"preference": "gpu"})
    with pytest.raises(ExecutionError, match="allow_cpu_fallback"):
        executor.execute(spec, tickets)
    spec["engine"]["allow_cpu_fallback"] = True
    result = executor.execute(spec, tickets)
    assert result["backends"] == ["polars-cpu"]
    assert any("ran on CPU" in w for w in result["warnings"])


def test_review_queue_masks_content(tickets):
    result = executor.execute(spec_for(("r", "route_review", {})), tickets)
    assert result["review_required"] == 3
    queue = lines((tickets / result["manifest"]).parent / "review.jsonl")
    assert "jane@example.com" not in json.dumps(queue)


def test_pseudonymize_vault_is_private_and_reversible(tickets):
    from atalla.security.redaction import restore

    spec = spec_for(("r", "redact_pii", {"mode": "pseudonymize", "vault_path": "vault.json"}),
                    ("e", "export", {"path": "p.jsonl"}))
    executor.execute(spec, tickets)
    assert (tickets / "vault.json").stat().st_mode & 0o777 == 0o600
    vault = json.loads((tickets / "vault.json").read_text())
    first = lines(tickets / "p.jsonl")[0]["message"]
    assert "jane@example.com" in restore(first, vault) and "jane@" not in first


def test_example_pipeline(tmp_path):
    import runpy
    import sys

    import yaml

    module = runpy.run_path(str(ROOT / "scripts/make_sample_data.py"))
    data = module["rows"](200, 7)
    pl.DataFrame(data).write_csv(tmp_path / "tickets.csv")
    spec = yaml.safe_load((ROOT / "examples/support-pipeline.yaml").read_text())
    result = executor.execute(spec, tmp_path)
    chat = lines(tmp_path / "exports/support-chat.jsonl")
    clean = pl.read_parquet(tmp_path / "exports/support-clean.parquet")
    assert len(chat) == clean.height > 150
    assert "@example.com" not in json.dumps(chat)
    assert result["duplicates_removed"] > 0 and set(clean["split"]) == {"train", "validation", "test"}
    leaked = clean.group_by("customer_message").agg(pl.col("split").n_unique())["split"].max()
    assert leaked == 1
    assert sys.modules.get("cudf") is None


def test_committed_schemas_match_models():
    for name, body in contracts.contracts().items():
        assert json.loads((ROOT / "schemas" / name).read_text()) == json.loads(json.dumps(body)), (
            f"run: atalla schema export schemas ({name} is stale)")
