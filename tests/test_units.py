import json

import polars as pl
import pytest

from atalla.ai import preparation, similarity, tokenization
from atalla.exceptions import ExecutionError, SecurityError
from atalla.quality import checks
from atalla.security import redaction
from atalla.security.sql_policy import check_read_only
from atalla.storage import huggingface
from atalla.transforms import tabular


def test_pii_patterns():
    text = "a@b.co 4111111111111111 1234567812345678 123-45-6789 10.0.0.1 +1 555-010-9999"
    kinds = [k for _, _, k in redaction.find(text)]
    assert kinds == ["EMAIL", "CREDIT_CARD", "US_SSN", "IPV4", "PHONE"]  # bad Luhn skipped
    assert redaction.find("order 20261210 version 1.2.3") == []
    hashed = redaction.Redactor("hash", b"k").redact("a@b.co and a@b.co")
    first, second = hashed.split(" and ")
    assert first == second and "a@b.co" not in hashed


def test_split_keeps_related_rows_together():
    frame = pl.DataFrame({"user": [f"u{i % 20}" for i in range(100)],
                          "text": [f"unique message {i}" for i in range(100)]})
    args = dict(fractions={"train": 0.8, "validation": 0.1, "test": 0.1}, seed=3,
                group_columns=["user"])
    first = tabular.split(frame, **args)
    assert first.equals(tabular.split(frame, **args))
    assert first.group_by("user").agg(pl.col("split").n_unique())["split"].max() == 1
    assert set(first["split"]) == {"train", "validation", "test"}
    with pytest.raises(ExecutionError):
        tabular.split(frame, {"train": 0.5})


def test_near_and_embedding_similarity():
    base = "the export job fails with a timeout after thirty minutes on large accounts"
    pairs = similarity.near_pairs([base, base + " today", "completely different words here", None], 0.7)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
    found = similarity.embedding_pairs([[1, 0], [0.999, 0.01], [0, 1], [0, 0]], 0.95)
    assert [(a, b) for a, b, _ in found] == [(0, 1)]


def test_rag_chunks_and_sft():
    frame = pl.DataFrame({"doc": ["d1"], "body": [" ".join(str(i) for i in range(10))]})
    chunks = preparation.rag_chunks(frame, "body", "doc", max_words=4, overlap=1)
    assert chunks["text"].to_list() == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]
    assert len(set(chunks["chunk_id"])) == 3
    data = pl.DataFrame({"q": ["hi", ""], "a": ["yo", "x"]})
    good, bad = preparation.sft_format(data, "q", "a", system_prompt="Be brief")
    assert [m["role"] for m in good["messages"][0]] == ["system", "user", "assistant"]
    assert bad.height == 1


def test_tokenizers_and_quality():
    assert tokenization.get_counter("regex")[0]("Hi, there!") == 4
    with pytest.raises(ExecutionError):
        tokenization.get_counter("gpt")
    frame = pl.DataFrame({"x": [1, 2, 3, 2, 1000], "y": ["a", "a", "a", "a", "b"]})
    assert checks.outliers(frame)["x"]["count"] == 1
    assert checks.imbalance(frame, "y")["majority_to_minority"] == 4
    leaked = pl.DataFrame({"t": ["Same  text", "same text"], "split": ["train", "test"]})
    assert checks.contamination(leaked, "t")["leaked_texts"] == 1


@pytest.mark.parametrize("sql", [
    "delete from t", "select 1; select 2", "copy t to 'x'", "attach 'x.db'",
    "set enable_external_access=true", "install httpfs", "create table a as select 1",
])
def test_sql_policy_refuses(sql):
    with pytest.raises(SecurityError):
        check_read_only(sql)


def test_sql_policy_allows_cte_and_window():
    check_read_only("with a as (select 1 x) select x, row_number() over () from a")


def test_sql_sandbox_blocks_other_files(tmp_path):
    from atalla.engines import duckdb_sql

    (tmp_path / "ok.csv").write_text("x\n1\n")
    (tmp_path / "secret.csv").write_text("x\n42\n")
    tables = {"ok": (str(tmp_path / "ok.csv"), "csv")}
    for sql in (f"select * from read_csv('{tmp_path}/secret.csv')", f"select * from '{tmp_path}/secret.csv'"):
        with pytest.raises(ExecutionError, match="Permission"):
            duckdb_sql.query(sql, tables)
    assert duckdb_sql.query("select * from ok", tables, max_rows=5)["rows"] == [[1]]
    assert duckdb_sql.query("select * from range(10)", tables, max_rows=3)["truncated"]
    with pytest.raises(ExecutionError, match="exceeded"):
        duckdb_sql.query(
            "select count(*) from range(100000000) a, range(100000) b where a.range+b.range=-1",
            tables, timeout=2)


class FakeHub:
    def __init__(self, private=True):
        self.private, self.calls = private, []

    def create_repo(self, *a, **k):
        self.calls.append("create")

    def repo_info(self, *a, **k):
        return type("I", (), {"private": self.private})

    def upload_file(self, **k):
        self.calls.append("upload")
        return type("C", (), {"oid": "abc123"})


def test_hugging_face_upload_needs_consent_and_private_repo(tmp_path):
    file = tmp_path / "a.parquet"
    file.write_bytes(b"x")
    with pytest.raises(SecurityError):
        huggingface.upload([file], "me/data", api=FakeHub())
    public = FakeHub(private=False)
    with pytest.raises(SecurityError):
        huggingface.upload([file], "me/data", confirm=True, api=public)
    assert "upload" not in public.calls
    result = huggingface.upload([file], "me/data", confirm=True, api=FakeHub())
    assert result["revision"] == "abc123" and len(result["files"][0]["sha256"]) == 64
