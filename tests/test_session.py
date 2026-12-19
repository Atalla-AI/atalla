"""Persistent session: the real supervisor and worker processes, with pandas in place of cuDF and a scripted (MOCKED) model. No GPU evidence."""

import json
import os
import signal
import tempfile
import time
from pathlib import Path

import pytest

from atalla.session import GpuSession, SessionError, assistant, codegen
from atalla.session.client import api_surface
from atalla.session.memory import Budget

pytest.importorskip("pandas")

CSV = "ticket_id,region,revenue_cents,created_at,text\n1,north,100,2026-12-01,late parcel\n2,south,900,2026-12-01,charged twice\n" \
      "3,,50,2026-12-02,call me at a@b.com\n1,north,100,2026-12-01,late parcel\n"


@pytest.fixture
def session():
    with tempfile.TemporaryDirectory(prefix="ats-") as folder:   # short: a Unix socket path is limited to about 100 bytes
        root = Path(folder)
        (root / "sales.csv").write_text(CSV)
        made = GpuSession.start(root, data_backend="pandas", model_backend="mock", wait_s=60)
        try:
            yield made
        finally:
            if made.alive():
                made.shutdown()


def load_model(session, *script):
    return session._request("model_load", {"model_id": "Qwen/Qwen3.5-4B", "script": list(script)})


def test_objects_stay_resident_and_files_are_read_once(session):
    raw = session.data.load(session.root / "sales.csv")
    clean = session.data.deduplicate(raw)
    assert (raw.rows_count, clean.rows_count, clean.info["removed"]) == (4, 3, 1)
    by_region = session.data.aggregate(clean, group_by=["region"], metrics={"revenue_cents": "sum"})
    assert by_region.rows[0] == {"region": "south", "revenue_cents_sum": 900}
    assert {"region": "(missing)", "revenue_cents_sum": 50} in by_region.rows
    again = GpuSession.start(session.root, data_backend="pandas", model_backend="mock")   # a cell rerun reconnects
    days = again.data.aggregate(clean.id, group_by=["created_at:day"], metrics={"revenue_cents": "sum"})
    assert {r["created_at_day"]: r["revenue_cents_sum"] for r in days.rows} == {"2026-12-01": 1000, "2026-12-02": 50}
    status = again.status()
    assert status["data"]["reads"] == 1 and status["state"] == "READY" and status["session_id"] == session.status()["session_id"]


def test_profile_and_sample_are_bounded_and_redacted(session):
    raw = session.data.load(session.root / "sales.csv")
    profile = session.data.profile(raw)
    assert profile["duplicate_rows"] == 1 and profile["columns"]["region"]["missing"] == 1
    assert "a@b.com" not in json.dumps(session.data.sample(raw, 10))


def test_refusals_keep_earlier_objects(session, tmp_path):
    raw = session.data.load(session.root / "sales.csv")
    outside = tmp_path / "x.csv"
    outside.write_text("a\n1\n")
    for call, code in ((lambda: session.data.load(outside), "BAD_REQUEST"),
                       (lambda: session.data.aggregate(raw, metrics={"nope": "sum"}), "BAD_REQUEST"),
                       (lambda: session.data.aggregate(raw, metrics={"text": "sum"}), "BAD_REQUEST"),
                       (lambda: session.data.profile("d9-1"), "STALE_HANDLE"),
                       (lambda: session.data.vector_index(raw, "text"), "NOT_READY")):
        with pytest.raises(SessionError) as refused:
            call()
        assert refused.value.code == code
    assert [o.id for o in session.objects()] == [raw.id]
    session.data.release(raw)
    assert session.objects() == []


def test_budget_refuses_without_touching_anything():
    budget = Budget.plan(97887)
    assert budget.data_mib == 35 * 1024 and budget.headroom_mib > 8 * 1024
    for bad in (lambda: budget.admit_data(40_000, 0, 90_000), lambda: budget.admit_data(100, budget.data_mib, 90_000),
                lambda: budget.admit_data(30_000, 0, 20_000), lambda: budget.admit_model(40_000)):
        with pytest.raises(SessionError) as refused:
            bad()
        assert refused.value.code == "OUT_OF_BUDGET"


def test_stale_handles_after_the_data_worker_dies_and_checkpoint_restore(session):
    raw = session.data.load(session.root / "sales.csv")
    try:
        session.checkpoint()
    except SessionError:
        pytest.skip("no Parquet engine for pandas here")
    os.killpg(session.status()["data"]["pid"], signal.SIGKILL)
    time.sleep(1)
    with pytest.raises(SessionError) as stale:
        session.data.profile(raw)
    assert stale.value.code == "STALE_HANDLE"
    restored = session.restore()
    assert restored["restored"][raw.id].startswith("d2-") and session.data.profile(restored["restored"][raw.id])["rows"] == 4


def test_model_loads_once_and_cancel_keeps_it(session):
    first = load_model(session, "ready", "a long reply that is cancelled", "ready")
    second = load_model(session)
    assert second["already_loaded"] and second["pid"] == first["pid"] and session.status()["model_loads"] == 1
    assert session.model.generate("hi")["text"] == "ready"
    seen = []

    def stop(text):
        seen.append(text)
        session.model.cancel("cancel-me-1")

    session.model.generate("long", request_id="cancel-me-1", on_text=stop)
    assert seen
    assert session.model.generate("again")["text"] == "ready" and session.status()["model"]["pid"] == first["pid"]


def test_assistant_runs_validated_tools_and_refuses_invented_ones(session):
    clean = session.data.deduplicate(session.data.load(session.root / "sales.csv"))
    plan = {"calls": [{"tool": "aggregate", "object": clean.id, "group_by": ["region"], "metric_column": "revenue_cents", "agg": "sum"},
                      {"tool": "aggregate", "object": clean.id, "metric_column": "password", "agg": "sum"}]}
    load_model(session, json.dumps(plan), "South leads with 900 [T1]; 12345 is invented.")
    events = []
    answer = session.assistant.ask("Which region earns most?", [clean], on_event=events.append)
    assert answer.results[0]["data"][0] == {"region": "south", "revenue_cents_sum": 900}
    assert answer.refused and answer.unverified_numbers == ["12345"] and answer.provenance == "MOCKED"
    assert any(e["type"] == "tool" for e in events) and any(e["type"] == "delta" for e in events)
    assert len(session.objects()) == 2, "figures read for an answer leave no derived object behind"
    ran = session.assistant.run_cell(answer.code, approved=True)
    assert "south" in ran["output"]
    applied = session.apply(answer.calls)
    assert applied["results"][0]["object"] in [o.id for o in session.objects()]


def test_generated_cells_are_checked_against_the_installed_api():
    api = api_surface(None)
    assert codegen.validate('r = session.data.aggregate("d1-1", group_by=["a"], metrics={"b": "sum"})\nprint(r.rows)', api) == []
    for bad in ("import os", "session.shutdown()", "session.data.release('d1-1')", "open('/etc/passwd')", "session.data.drop_table('x')",
                "session.data.aggregate('d1-1', frobnicate=1)", "session.__class__", "r = (lambda: 1)()", "session = None", "print(1)"):
        assert codegen.validate(bad, api), bad


def test_model_cells_are_repaired_not_trusted(session):
    session.data.load(session.root / "sales.csv")
    load_model(session, "```python\nimport os\n```", "```python\nprint(session.objects())\n```")
    proposal = session.assistant.propose_cell("list my datasets")
    assert proposal["valid"] and len(proposal["attempts"]) == 2 and proposal["attempts"][0]["problems"]


def test_run_cell_needs_approval_and_shutdown_frees_workers(session):
    with pytest.raises(SessionError) as refused:
        session.assistant.run_cell("print(session.objects())")
    assert refused.value.code == "AUTH_REQUIRED"
    assert session.shutdown()["state"] == "CLOSED"
    assert not session.alive()


def test_unverified_numbers():
    results = [{"data": [{"v": 2445921732}]}]
    assert assistant.unverified_numbers("Total 2,445,921,732 [T1], about 24459217 dollars", results, "") == ["24459217"]


def test_studio_routes_are_typed_and_reach_the_same_session(session):
    from atalla.runtime.api import ChatHttpError, Runtime
    from atalla.runtime.cloud_worker import allowed
    from atalla.runtime.workspace import Workspace

    store = Workspace(session.root / "runtime")
    store.add_dataset("sales.csv", CSV.encode())
    runtime = Runtime(store, session=GpuSession(session.root))
    session.shutdown()
    live = GpuSession.start(session.root, data_backend="pandas", model_backend="mock", data_folders=[store.root], wait_s=60)
    runtime.session = live
    loaded = runtime.post_workspace_load({"dataset_id": "sales"})["object"]
    assert runtime.get_workspace_status({})["objects"][0]["id"] == loaded["id"]
    assert allowed("POST", "workspace/ask") and allowed("GET", "workspace/status") and not allowed("POST", "workspace/run_cell")
    for body in ({"method": "load", "params": {"path": "/etc/passwd"}}, {"method": "checkpoint"}, {"code": "import os"}):
        with pytest.raises(ChatHttpError):
            runtime.post_workspace_data(body)
    with pytest.raises(ChatHttpError):
        runtime.post_workspace_shutdown({})
    assert live.alive()
    live.shutdown()


def test_session_chat_engine_shares_the_model_and_close_unloads_nothing(session):
    from atalla.inference.protocol import ChatRequest
    from atalla.session.chat import SessionChatEngine

    load_model(session, "shared reply", "second")
    engine = SessionChatEngine(session)
    ask = ChatRequest(request_id="req-12345678", workspace_id="default", model_id="Qwen/Qwen3.5-4B",
                      messages=[{"role": "user", "content": "hi"}])
    assert "".join(d.text for d in engine.stream(ask)) == "shared reply"
    engine.close()
    assert engine.health().state == "READY" and session.status()["model_loads"] == 1


def test_an_exploding_join_is_estimated_before_it_runs(session):
    raw = session.data.load(session.root / "sales.csv")
    estimate = session._request("data", {"method": "join", "params": {"left": raw.id, "right": raw.id, "on": "region"}})["object"]
    assert estimate["rows"] == 6      # 2x2 north + south + the null key, which matches itself


def test_timestamp_text_columns_tell_the_model_how_to_group_by_day(session):
    (session.root / "t.csv").write_text("at,name\n2026-12-01T10:00:00+00:00,a\n2026-12-02T11:30:00+00:00,b\n")
    loaded = session.data.load(session.root / "t.csv")
    assert "at:day" in loaded.columns["at"] and loaded.columns["name"] in ("object", "str")


def test_chat_and_ask_know_the_session_and_the_served_model(session, monkeypatch):
    from atalla.inference.protocol import ChatRequest
    from atalla.session.chat import SessionChatEngine

    session.data.load(session.root / "sales.csv", name="sales_raw")
    load_model(session, "reply")
    engine = SessionChatEngine(session)
    assert engine.health().detail.startswith("Qwen/Qwen3.5-4B ")
    turns = [{"role": "system", "content": "dataset note"}, {"role": "user", "content": "x" * 7000}, {"role": "assistant", "content": "y" * 3000},
             {"role": "user", "content": "which model are you?"}]
    sent = engine._messages(ChatRequest(request_id="req-12345678", workspace_id="default", model_id="Qwen/Qwen3.5-4B", messages=turns))
    assert [m["role"] for m in sent] == ["system", "user"]
    assert "Qwen/Qwen3.5-4B" in sent[0]["content"] and "sales_raw (frame" in sent[0]["content"] and "dataset note" in sent[0]["content"]


def test_the_briefing_names_what_each_object_was_made_from():
    from atalla.session.briefing import briefing

    objects = [{"id": "d1-1", "name": "left", "kind": "frame", "rows": 2, "lineage": [{"op": "load", "parents": []}]},
               {"id": "d1-2", "name": "both", "kind": "frame", "rows": 2, "lineage": [{"op": "join", "parents": ["d1-1", "d1-9"]}]}]
    assert "both (frame, 2 rows): join; last step used only left" in briefing({}, objects, "m")


def test_a_large_catalogue_keeps_the_object_the_question_names():
    from atalla.session.assistant import MAX_CATALOGUE, catalogue

    objects = [{"id": f"d1-{n}", "name": f"table_{n}", "kind": "frame", "rows": 1, "columns": {"c": "int64"}, "info": {}} for n in range(60)]
    newest = catalogue(objects, [])
    assert len(newest) == MAX_CATALOGUE and newest[0]["name"] == "table_28"
    assert catalogue(objects, [], "how many rows in table_1?")[0]["name"] == "table_1"
