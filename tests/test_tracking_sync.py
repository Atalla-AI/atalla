import hashlib
import json
import threading

import pytest

import atalla
from atalla.runtime.cloud_worker import allowed
from atalla.session.client import DataApi
from atalla.tracking import record, sync
from atalla.tracking.errors import TrackingError
from atalla.tracking.run import _ACTIVE


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("ATALLA_RUNS_DIR", str(tmp_path))
    _ACTIVE.clear()
    yield tmp_path
    _ACTIVE.clear()


def test_offline_default_is_unchanged_and_not_shared(runs):
    run = atalla.init("p", id="off", directory=str(runs))
    run.log({"x": 1}, step=1)
    assert run.status()["sync_state"] == "LOCAL_ONLY" and run.status()["sync_mode"] == "local"
    assert sync.list_runs(runs)["runs"] == []
    with pytest.raises(PermissionError):
        sync.read_batch(runs, "p", "off")
    with pytest.raises(PermissionError):
        sync.acknowledge(runs, "p", "off", 1)


def test_unknown_mode_is_refused():
    with pytest.raises(TrackingError):
        atalla.init("p", mode="sync-everything")


def test_online_run_is_listed_pending_without_a_url_until_acked(runs):
    run = atalla.init("p", id="on", mode="online")
    run.log({"loss": 0.5}, step=1)
    listed = sync.list_runs(runs)["runs"][0]
    assert listed["run_id"] == "on" and listed["sync_state"] == "PENDING" and listed["events"] == 1
    assert run.url.endswith("/app/runs")          # no deep link before an acknowledgement
    sync.acknowledge(runs, "p", "on", 1)
    assert run.url.endswith("/app/runs/on")
    assert run.status()["sync_state"] == "PENDING"   # still running: not complete
    run.finish()
    assert run.status()["sync_state"] == "SYNCED"


def test_projection_never_carries_rows_paths_prompts_or_reports(runs, tmp_path):
    run = atalla.init("p", id="pr", mode="online")
    run.log_table("secret_table", ["name", "ssn"], [["ann", "123-45-6789"], ["bo", "987-65-4321"]])
    run.log_report({"narrative": "customer ann said hello"})
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"abc")
    run.log_artifact(str(artifact), "weights")
    run._emit("mystery", {"prompt": "tell me secrets"})
    batch = sync.read_batch(runs, "p", "pr")
    text = json.dumps(batch)
    for leaked in ("123-45-6789", "ann", "hello", "model.bin", "tell me secrets", "987-65"):
        assert leaked not in text, leaked
    kinds = [e["kind"] for e in batch["events"]]
    assert kinds == ["table", "report", "artifact", "mystery"]          # nothing is dropped, so seq stays contiguous
    assert [e["seq"] for e in batch["events"]] == [1, 2, 3, 4]
    assert batch["events"][0]["data"] == {"name_sha256": hashlib.sha256(b"secret_table").hexdigest()[:16], "columns": 2, "row_count": 2}
    assert "secret_table" not in text and "weights" not in text      # names (possibly file-derived) travel as hashes unless the run opts in
    assert batch["events"][1]["data"] is None and batch["events"][3]["data"] is None


def test_cursor_is_contiguous_and_bounded(runs):
    run = atalla.init("p", id="cur", mode="online")
    for i in range(5):
        run.log({"v": i}, step=i)
    first = sync.read_batch(runs, "p", "cur", after=0, limit=2)
    assert [e["seq"] for e in first["events"]] == [1, 2] and first["next"] == 2 and first["more"] is True
    second = sync.read_batch(runs, "p", "cur", after=first["next"], limit=2)
    assert [e["seq"] for e in second["events"]] == [3, 4]
    last = sync.read_batch(runs, "p", "cur", after=4, limit=999)
    assert [e["seq"] for e in last["events"]] == [5] and last["more"] is False
    assert sync.read_batch(runs, "p", "cur", after=5)["events"] == []
    with pytest.raises(TrackingError):
        sync.read_batch(runs, "p", "cur", after=-1)


def test_acknowledgement_is_monotonic_and_cannot_pass_the_journal(runs):
    run = atalla.init("p", id="ack", mode="online")
    run.log({"v": 1}, step=1); run.log({"v": 2}, step=2)
    assert sync.acknowledge(runs, "p", "ack", 2)["acked_seq"] == 2
    assert sync.acknowledge(runs, "p", "ack", 1)["acked_seq"] == 2     # never goes backwards
    with pytest.raises(TrackingError):
        sync.acknowledge(runs, "p", "ack", 3)
    oct_mode = (runs / "p" / "ack" / "sync.json").stat().st_mode & 0o777
    assert oct_mode == 0o600


@pytest.mark.parametrize("project,run", [("..", "x"), ("p", ".."), ("p/../q", "x"), ("p", "a/b"), ("", "x"), ("p", "x" * 80), ("/etc", "passwd")])
def test_no_path_traversal(runs, project, run):
    with pytest.raises((TrackingError, LookupError)):
        sync.read_batch(runs, project, run)


def test_symlinked_run_directory_is_refused(runs, tmp_path):
    atalla.init("p", id="real", mode="online").log({"v": 1}, step=1)
    (runs / "p" / "link").symlink_to(runs / "p" / "real")
    with pytest.raises(LookupError):
        sync.read_batch(runs, "p", "link")
    assert [r["run_id"] for r in sync.list_runs(runs)["runs"]] == ["real"]


def test_damaged_journal_serves_only_its_valid_prefix(runs):
    run = atalla.init("p", id="bad", mode="online")
    run.log({"v": 1}, step=1); run.log({"v": 2}, step=2)
    path = runs / "p" / "bad" / "events.jsonl"
    path.write_bytes(path.read_bytes() + b'{"e": {"seq": 3, "oops"')
    batch = sync.read_batch(runs, "p", "bad")
    assert [e["seq"] for e in batch["events"]] == [1, 2] and batch["journal_ok"] is False and "damaged" in batch["journal_problem"]


def test_reads_do_not_create_files(runs):
    before = sorted(p.name for p in runs.rglob("*"))
    sync.list_runs(runs)
    with pytest.raises(LookupError):
        sync.read_batch(runs, "p", "missing")
    assert sorted(p.name for p in runs.rglob("*")) == before


def test_two_threads_appending_keep_the_journal_contiguous(runs):
    run = atalla.init("p", id="mt", mode="online")
    other = atalla.init("p", id="mt", mode="online", resume="allow")
    def work(r):
        for i in range(25):
            r.log({"v": i})
    threads = [threading.Thread(target=work, args=(r,)) for r in (run, other)]
    [t.start() for t in threads]; [t.join() for t in threads]
    batch = sync.read_batch(runs, "p", "mt", limit=200)
    assert [e["seq"] for e in batch["events"]] == list(range(1, 51)) and batch["journal_ok"]


class FakeSession:
    def __init__(self):
        self.fail = False
    def _request(self, kind, body):
        if self.fail:
            raise RuntimeError("boom")
        assert kind == "data"
        return {"object": {"id": "h9", "name": "keep_x", "version": 2, "kind": "frame", "rows": 5, "columns": {}, "bytes": 10, "lineage": [], "info": {}}, "rows": [{"region": "south", "secret_col_sum": 1}]}


def test_session_operations_are_recorded_automatically_without_parameters(runs):
    client = DataApi(FakeSession())
    client.aggregate("h1", group_by=["region"], metrics={"revenue_cents": ["sum"]}, name="keep_x")   # no run: records nothing
    run = atalla.init("p", id="auto", mode="online")
    client.aggregate("h1", group_by=["region"], metrics={"secret_col": ["sum"]}, name="keep_x")
    client._session.fail = True
    with pytest.raises(RuntimeError):
        client.filter("h1", "ssn", "==", "123-45-6789")
    batch = sync.read_batch(runs, "p", "auto")
    events = [e for e in batch["events"] if e["kind"] == "operation"]
    assert [e["data"]["method"] for e in events] == ["aggregate", "filter"]
    assert events[0]["data"]["outputs"] == [{"id": "h9", "version": 2, "kind": "frame", "rows": 5, "name_sha256": hashlib.sha256(b"keep_x").hexdigest()[:16]}]
    assert events[0]["data"]["inputs"] == [{"id": "h1"}] and events[1]["data"]["ok"] is False and events[1]["data"]["error_code"] == "RuntimeError"
    assert "123-45-6789" not in json.dumps(batch) and "secret_col" not in json.dumps(batch)
    run.finish()
    client._session.fail = False
    client.aggregate("h1")                                  # finished run: no more events
    assert sync.read_batch(runs, "p", "auto")["last_seq"] == len(events)


def test_offline_run_records_nothing_automatically(runs):
    run = atalla.init("p", id="offrun", directory=str(runs))
    DataApi(FakeSession()).aggregate("h1")
    assert run.status()["events"] == 0


def test_routes_are_allowlisted_for_the_cloud_worker():
    assert allowed("GET", "tracking/runs") and allowed("GET", "tracking/events?run=a&project=b&after=0") and allowed("POST", "tracking/ack")
    assert not allowed("GET", "tracking/ack") and not allowed("POST", "tracking/runs") and not allowed("GET", "tracking/file")


BIG = [2**53, 2**53 + 1, 9_007_199_254_740_993, 2**63 - 1, -(2**63), -(2**53) - 1, 123_456_789_012_345_678_901_234_567_890]


def test_integers_beyond_javascript_precision_travel_as_strings_and_round_trip(runs):
    run = atalla.init("p", id="big", mode="online")
    for i, value in enumerate(BIG):
        run.log({"revenue_cents": value, "safe": 2**53 - 1, "ratio": 0.1}, step=i)
    batch = sync.read_batch(runs, "p", "big", limit=200)
    assert batch["events"][0]["projection"] == "atalla.projection/2"
    wire_text = json.dumps(batch)
    decoded = json.loads(wire_text)
    for value, event in zip(BIG, decoded["events"]):
        assert event["data"]["revenue_cents"] == {"$int64": str(value)}                 # never a number a browser could round
        assert sync.unwire(event["data"])["revenue_cents"] == value
        assert event["data"]["safe"] == 2**53 - 1 and event["data"]["ratio"] == 0.1      # safe ints and floats are untouched
    # nothing a browser parses as a bare number exceeds 2**53
    import re
    assert not [m for m in re.findall(r"(?<![\"\w.])-?\d{17,}(?![\"\w.])", wire_text)]


def test_big_integers_inside_operations_and_pipelines_are_wrapped_too(runs):
    run = atalla.init("p", id="bigops", mode="online")
    run._emit("operation", {"method": "aggregate", "ok": True, "seconds": 1.0, "inputs": [], "outputs": [{"id": "h", "name": "n", "version": 1, "kind": "frame", "rows": 2**60}]})
    run._emit("pipeline", {"original_rows": 2**62, "final_rows": 5, "steps": [{"op": "x", "rows_in": 2**55, "rows_out": 1}]})
    events = sync.read_batch(runs, "p", "bigops")["events"]
    assert events[0]["data"]["outputs"][0]["rows"] == {"$int64": str(2**60)}
    assert events[1]["data"]["original_rows"] == {"$int64": str(2**62)} and events[1]["data"]["steps"][0]["rows_in"] == {"$int64": str(2**55)}
    assert sync.unwire(events[1]["data"])["original_rows"] == 2**62


def test_names_travel_in_plain_only_for_runs_that_opt_in(runs):
    off = atalla.init("p", id="no-labels", mode="online")
    off.log_table("customers_private_file", ["a"], [[1]])
    on = atalla.init("p", id="labels", mode="online", tags=["share-labels"])
    on.log_table("customers_private_file", ["a"], [[1]])
    assert "customers_private_file" not in json.dumps(sync.read_batch(runs, "p", "no-labels"))
    assert sync.read_batch(runs, "p", "labels")["events"][0]["data"]["name"] == "customers_private_file"


def test_acknowledgements_from_racing_threads_stay_monotonic_and_leave_no_litter(runs):
    import threading
    run = atalla.init("p", id="race", mode="online")
    for i in range(40):
        run.log({"v": i}, step=i)
    run.finish()
    for round_ in range(5):
        directory = sync._locate(runs, "p", "race")
        sync_file = directory / sync.ACK_FILE
        sync_file.unlink(missing_ok=True)
        order = list(range(1, 41))
        (order.reverse() if round_ % 2 else None)
        threads = [threading.Thread(target=sync.write_ack, args=(directory, seq, 40)) for seq in order]
        [t.start() for t in threads]; [t.join(10) for t in threads]
        assert sync.read_ack(directory) == 40
        assert not [f for f in directory.iterdir() if f.name.endswith(".tmp")]


def test_a_failed_ack_write_keeps_the_old_value_and_a_retry_succeeds(runs, monkeypatch):
    run = atalla.init("p", id="fail", mode="online")
    run.log({"v": 1}, step=1); run.log({"v": 2}, step=2)
    directory = sync._locate(runs, "p", "fail")
    assert sync.write_ack(directory, 1, 3) == 1
    real = sync.os.replace
    monkeypatch.setattr(sync.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        sync.write_ack(directory, 2, 3)
    assert sync.read_ack(directory) == 1 and not [f for f in directory.iterdir() if f.name.endswith(".tmp")]
    monkeypatch.setattr(sync.os, "replace", real)
    assert sync.write_ack(directory, 2, 3) == 2 and sync.write_ack(directory, 1, 3) == 2      # retry works; going backwards is ignored
