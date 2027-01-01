import json
import os
import zipfile

import pytest

import atalla
from atalla import Dataset, Pipeline
from atalla.tracking import (BundleRejected, JournalCorrupt, RunConflict, RunStateError, SchemaUnsupported, TrackingError,
                             validate_bundle)

ROWS, DISTINCT = 20_000, 15_000   # every id below 15000 appears once, ids 15000..19999 repeat an earlier row exactly



def _src_env():
    """This checkout's src first, then whatever the test interpreter already needs (its dependencies): a bare PYTHONPATH=src would hide them."""
    import os
    import pathlib
    src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH", "")]))}

def make_csv(path):
    lines = ["id,group,message"]
    for i in range(ROWS):
        n = i if i < DISTINCT else i - DISTINCT
        lines.append(f"{n},g{n % 7},message number {n}")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def start(work, **kw):
    return atalla.init("proj", id=kw.pop("id", "r1"), directory=str(work / "runs"), **kw)


def test_lazy_export_and_import_stays_light():
    import subprocess, sys
    code = "import sys, atalla; print('atalla.tracking' in sys.modules, 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_src_env()).stdout.split()
    assert out == ["False", "False"]


def test_pipeline_result_is_recorded_with_measured_counts_and_verified_independently(work):
    make_csv(work / "d.csv")
    result = Pipeline().load(Dataset.from_csv(work / "d.csv")).profile().remove_duplicates().export("out/c.parquet").execute()
    assert result["original_rows"] == ROWS and result["final_rows"] == DISTINCT    # independent arithmetic, not the SDK's own claim
    run = start(work, config={"engine": "cpu", "seed": 42})
    receipt = run.log_pipeline(result)
    run.log({"data/rows_in": result["original_rows"], "data/rows_out": result["final_rows"]}, step=1)
    assert receipt["seq"] == 1 and not receipt["duplicate"]
    pipeline = run._journal.events[0]["data"]
    assert pipeline["original_rows"] == ROWS and pipeline["duplicates_removed"] == ROWS - DISTINCT and pipeline["steps"]
    assert run.summary()["data/rows_out"] == {"latest": DISTINCT, "min": DISTINCT, "max": DISTINCT, "count": 1}
    run.finish()
    bundle = validate_bundle(run.export_bundle())
    assert bundle["run"]["event_count"] == 2 and [e["seq"] for e in bundle["events"]] == [1, 2]
    assert "message number" not in json.dumps(bundle)        # no row values travel


def test_same_event_is_noop_conflict_is_refused_and_second_run_needs_new_id(work):
    run = start(work)
    first = run.log({"loss": 0.5}, step=3)
    again = run.log({"loss": 0.5}, step=3)
    assert again["duplicate"] and again["seq"] == first["seq"] and run.status()["events"] == 1
    run.log({"loss": 0.4}, step=3)                                  # same step, different value is a distinct event
    with pytest.raises(RunConflict):
        run.log({"loss": 0.1}, step=3, event_id=first["event_id"])
    assert run.status()["events"] == 2
    other = start(work, id="r2")
    assert other.status()["events"] == 0


def test_resume_same_identity_and_refuse_mismatch(work):
    run = start(work)
    run.log({"a": 1}, step=1)
    again = start(work)
    assert again.status()["events"] == 1
    (run.directory / "run.json").write_text(json.dumps({**json.loads((run.directory / "run.json").read_text()), "project": "else"}))
    with pytest.raises(RunConflict):
        start(work)
    with pytest.raises(RunConflict):
        atalla.init("proj", id="nope", resume="must", directory=str(work / "runs"))


def test_finished_run_accepts_no_events_and_context_manager_marks_failure(work):
    run = start(work)
    run.finish()
    with pytest.raises(RunStateError):
        run.log({"x": 1})
    with pytest.raises(ValueError):
        with start(work, id="r3") as failing:
            raise ValueError("boom")
    assert failing.state == "FAILED"


def test_truncated_journal_keeps_valid_prefix_and_reports(work):
    run = start(work)
    for i in range(3):
        run.log({"v": i}, step=i)
    path = run._journal.path
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 20])                         # crash mid-write of the last line
    status = start(work).status()
    assert status["events"] == 2 and not status["journal_ok"] and "line 3" in status["journal_problem"]
    with pytest.raises(JournalCorrupt):
        start(work).log({"v": 9}, step=9)


def test_redaction_nonfinite_and_limits(work):
    run = start(work, config={"hf_token": "hf_" + "a" * 30, "note": "see /home/user/secret/data.csv", "code": "ok"})
    cfg = json.loads((run.directory / "run.json").read_text())["config"]
    assert cfg["hf_token"] == "[REDACTED]" and "/home/user" not in cfg["note"] and cfg["code"] == "ok"
    with pytest.raises(TrackingError):
        run.log({"loss": float("nan")})
    with pytest.raises(TrackingError):
        run.log({"loss": "high"})
    with pytest.raises(TrackingError):
        run.log_table("t", ["a"], [[1]] * 201)
    with pytest.raises(TrackingError):
        run.log_inference({"model_id": "m", "prompt": "hello"})
    run.log_report({"note": "atalla1." + "A" * 40})
    assert "atalla1." not in json.dumps(run._journal.events)


def test_artifact_records_hash_not_bytes_and_refuses_symlink(work):
    (work / "f.txt").write_text("hello")
    (work / "link").symlink_to(work / "f.txt")
    run = start(work)
    receipt = run.log_artifact(str(work / "f.txt"), "greeting", "text")
    data = run._journal.events[receipt["seq"] - 1]["data"]
    assert data["bytes"] == 5 and len(data["sha256"]) == 64 and data["content_included"] is False and data["file"] == "f.txt"
    with pytest.raises(TrackingError):
        run.log_artifact(str(work / "link"), "x")


def test_gpu_and_inference_are_honest_on_a_cpu_host(work):
    run = start(work)
    run.log_gpu()
    gpu = run._journal.events[-1]["data"]
    assert gpu["available"] is False or gpu["scope"] == "whole_device"
    run.log_inference({"model_id": "m", "engine": "mock", "tokens_per_s": 12.5, "label": "synthetic"})
    assert run._journal.events[-1]["data"]["label"] == "synthetic"


def rewrite(path, members):
    out = path.with_name("x.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return out


def test_bundle_rejections(work):
    run = start(work)
    run.log({"a": 1}, step=1)
    good = run.export_bundle()
    members = {n: zipfile.ZipFile(good).read(n) for n in ("run.json", "events.jsonl", "SHA256SUMS")}
    with pytest.raises(BundleRejected, match="exactly"):
        validate_bundle(rewrite(good, {**members, "../evil": b"x"}))
    with pytest.raises(BundleRejected, match="SHA256SUMS"):
        validate_bundle(rewrite(good, {**members, "events.jsonl": members["events.jsonl"] + b"\n"}))
    (work / "junk.zip").write_bytes(b"not a zip")
    with pytest.raises(BundleRejected):
        validate_bundle(work / "junk.zip")
    bomb = rewrite(good, {**members, "events.jsonl": b"0" * 70_000_000})
    with pytest.raises(BundleRejected, match="expands"):
        validate_bundle(bomb)
    future = json.loads(members["run.json"]) | {"schema": "atalla.run/2"}
    import hashlib
    payload = json.dumps(future).encode()
    sums = f"{hashlib.sha256(payload).hexdigest()}  run.json\n{hashlib.sha256(members['events.jsonl']).hexdigest()}  events.jsonl\n".encode()
    with pytest.raises(SchemaUnsupported, match="update"):
        validate_bundle(rewrite(good, {"run.json": payload, "events.jsonl": members["events.jsonl"], "SHA256SUMS": sums}))
