import json
import sys
import threading
from pathlib import Path

import pytest

from atalla.core.registry import OPERATIONS
from atalla.session import workflows as W
from atalla.tracking import sync
from atalla.tracking.run import _ACTIVE
sys.path.insert(0, str(Path(__file__).parent))
from support.fake_gpu import FakeGpu, Session, make_tables

FIXTURE = Path(__file__).parent / "fixtures" / "studio-workflows.json"
STUDIO = Path(__file__).resolve().parents[2] / "atalla-studio/src/lib/generated/workflows.json"
SAMPLES = json.loads(FIXTURE.read_text())
BY_ID = {w["id"]: w for w in SAMPLES}
ANALYZE = [w["id"] for w in SAMPLES if w["category"] == "analyze"]
PERSIST = [w["id"] for w in SAMPLES if w["category"] == "persist"]
RELEASE = [w["id"] for w in SAMPLES if w["category"] == "release"]


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("ATALLA_RUNS_DIR", str(tmp_path))
    _ACTIVE.clear()
    yield
    _ACTIVE.clear()


def runner(gate=None):
    gpu = FakeGpu(gate)
    return W.WorkflowRunner(Session(gpu)), gpu


def run(r, wid, key=None, **kw):
    e = r.start(BY_ID[wid], key=key or f"k-{wid}", wait=True, **kw)    # one key per workflow: a key never stands for two different workflows
    return e


def test_fixture_matches_studio_when_the_checkout_is_present():
    if STUDIO.exists():
        assert json.loads(STUDIO.read_text()) == SAMPLES, "copy atalla-studio/src/lib/generated/workflows.json to atalla/tests/fixtures/studio-workflows.json"


def test_the_19_templates_keep_their_ids_and_categories():
    assert len(SAMPLES) == 19 and (len(ANALYZE), len(PERSIST), len(RELEASE)) == (8, 6, 5)


def test_every_shipped_workflow_validates():
    for w in SAMPLES:
        assert W.validate(w) == [], w["id"]


def test_portable_operation_ports_match_the_registry():
    for name, spec in W.OPS.items():
        if name in OPERATIONS:
            op = OPERATIONS[name].describe()
            assert [p["name"] for p in op["inputs"]] == [p for p, _ in spec.inputs] or name == "load", name
            assert [p["name"] for p in op["outputs"]] == list(spec.outputs), name


def test_validation_names_every_problem():
    base = json.loads(json.dumps(BY_ID["revenue-by-region"]))
    def with_(mut):
        w = json.loads(json.dumps(base)); mut(w); return W.validate(w)
    assert any("not an operation" in p for p in with_(lambda w: w["nodes"][0].__setitem__("op", "rm_rf")))
    assert any("dataset is required" in p for p in with_(lambda w: w["nodes"][0]["params"].clear()))
    assert any("no input" in p for p in with_(lambda w: w["edges"][0].__setitem__("target_port", "left")))
    assert any("no output" in p for p in with_(lambda w: w["edges"][0].__setitem__("source_port", "left")))
    assert any("not connected" in p for p in with_(lambda w: w["edges"].pop(0)))
    assert any("connected 2 times" in p for p in with_(lambda w: w["edges"].append(dict(w["edges"][0]))))
    assert any("keep_as" in p for p in with_(lambda w: w["nodes"][1]["params"].__setitem__("keep_as", "sales_clean")))
    assert any("does not exist" in p for p in with_(lambda w: w["edges"][0].__setitem__("source", "ghost")))
    assert W.validate({"schema": "nope"}) and W.validate("x")


def test_a_cycle_is_detected():
    w = json.loads(json.dumps(BY_ID["revenue-by-region"]))
    w["nodes"].append({"id": "extra", "op": "profile", "params": {}, "position": {"x": 0, "y": 0}})
    w["edges"] += [{"source": "extra", "target": "by_region", "source_port": "out", "target_port": "in"}]
    w["edges"] = [e for e in w["edges"] if not (e["target"] == "by_region" and e["source"] == "load")] + [{"source": "by_region", "target": "extra", "source_port": "out", "target_port": "in"}]
    assert any("cycle" in p for p in W.validate(w))


def test_analyze_and_persist_workflows_run_and_keep_the_model_and_data():
    r, gpu = runner()
    for wid in ANALYZE + PERSIST:
        e = run(r, wid)
        assert e.state == "succeeded", (wid, e.error, e.steps)
        assert all(s["state"] == "done" for s in e.steps), wid
        assert e.narration and e.run_id in e.narration["prompt"], wid
    assert gpu.model and gpu.model_loads == 1                                  # nothing unloaded, no reload
    assert "unload" not in gpu.timeline and "release" not in gpu.calls


def test_measured_results_equal_an_independent_cpu_baseline_and_name_run_and_versions():
    r, gpu = runner()
    e = run(r, "revenue-by-region")
    raw, _, _ = make_tables()
    clean = {tuple(x.items()): x for x in raw}.values()
    expected = {}
    for row in clean:
        expected[row["region"]] = expected.get(row["region"], 0) + row["revenue_cents"]
    measured = next(x for x in e.evidence if x["op"] == "aggregate")["data"]
    assert {row["region"]: row["revenue_cents_sum"] for row in measured["rows"]} == expected      # exact, including the 2**53 amount
    assert measured["object"]["name"].startswith("wf_revenue-by-region") and measured["object"]["version"] == 1
    prompt = e.narration["prompt"]
    assert f"run {e.run_id}" in prompt and "sales_clean v1" in prompt and "Use only the measured evidence" in prompt
    assert len(prompt) < W.MAX_EVIDENCE_CHARS + 800


def test_starting_twice_with_the_same_key_runs_once():
    r, gpu = runner()
    first = r.start(BY_ID["keep-revenue-by-region"], key="same", wait=True)
    before = len(gpu.calls)
    again = r.start(BY_ID["keep-revenue-by-region"], key="same", wait=True)
    assert again is first and len(gpu.calls) == before
    assert sum(1 for o in gpu.objects() if o.name == "keep_revenue_by_region") == 1
    other = r.start(BY_ID["keep-revenue-by-region"], key="different", wait=True)
    assert other.id != first.id
    assert sum(1 for o in gpu.objects() if o.name == "keep_revenue_by_region") == 2              # PR #39 default: a new version, nothing overwritten


def test_explicit_reuse_does_not_recompute():
    r, gpu = runner()
    r.start(BY_ID["keep-revenue-by-region"], key="a", wait=True, reuse="existing")
    r.start(BY_ID["keep-revenue-by-region"], key="b", wait=True, reuse="existing")
    assert sum(1 for o in gpu.objects() if o.name == "keep_revenue_by_region") == 1
    assert gpu.calls.count("aggregate") == 1


def test_a_failing_step_stops_the_run_and_never_asks_qwen():
    r, gpu = runner()
    w = json.loads(json.dumps(BY_ID["high-value-orders"]))
    next(n for n in w["nodes"] if n["op"] == "filter")["params"]["column"] = "no_such_column"
    e = r.start(w, key="x", wait=True, narration="generate")
    assert e.state == "failed" and "no_such_column" in e.error
    assert [s["state"] for s in e.steps][-3:] == ["failed", "skipped", "skipped"] or "skipped" in [s["state"] for s in e.steps]
    assert e.narration is None


def test_cancellation_between_nodes():
    gate_open, entered = threading.Event(), threading.Event()
    def gate(method):
        if method == "aggregate":
            entered.set(); gate_open.wait(5)
    r, gpu = runner(gate)
    e = r.start(BY_ID["revenue-by-region"], key="c")
    assert entered.wait(5)
    r.cancel(e.id)
    gate_open.set(); e.done.wait(5)
    assert e.state == "cancelled" and e.steps[-1]["state"] == "cancelled" and e.narration is None


def test_executions_are_serialized_on_the_gpu():
    active, peak = [0], [0]
    lock = threading.Lock()
    def gate(method):
        with lock:
            active[0] += 1; peak[0] = max(peak[0], active[0])
        threading.Event().wait(0.02)
        with lock:
            active[0] -= 1
    r, _ = runner(gate)
    execs = [r.start(BY_ID["revenue-by-region"], key=f"k{i}") for i in range(4)]
    [e.done.wait(10) for e in execs]
    assert all(e.state == "succeeded" for e in execs) and peak[0] == 1


def test_tracking_records_steps_and_operations_in_the_same_run(tmp_path):
    r, gpu = runner()
    e = r.start(BY_ID["revenue-by-region"], key="t", track="online", wait=True)
    batch = sync.read_batch(tmp_path, "studio-workflows", e.run_id)
    kinds = [x["kind"] for x in batch["events"]]
    assert kinds.count("step") == len(BY_ID["revenue-by-region"]["nodes"]) and "operation" in kinds and batch["status"] == "FINISHED"
    steps = [x["data"] for x in batch["events"] if x["kind"] == "step"]
    assert [t["state"] for t in steps] == ["done"] * len(steps) and steps[0]["workflow"] == "revenue-by-region"
    ops = [x["data"] for x in batch["events"] if x["kind"] == "operation"]
    assert ops[0]["method"] == "aggregate" and "name" not in ops[0]["outputs"][0] and len(ops[0]["outputs"][0]["name_sha256"]) == 16
    assert all(x["data"] is None or "rows" not in json.dumps(x["data"]) or x["kind"] == "operation" for x in batch["events"])   # evidence rows never enter the run record


def test_offline_tracking_is_not_offered_to_studio(tmp_path):
    r, _ = runner()
    e = r.start(BY_ID["revenue-by-region"], key="o", track="offline", wait=True)
    assert sync.list_runs(tmp_path)["runs"] == [] and e.state == "succeeded"


def test_invalid_start_arguments_and_missing_objects_are_refused_before_running():
    r, gpu = runner()
    with pytest.raises(W.WorkflowError):
        r.start(BY_ID["revenue-by-region"], key="a", track="everywhere")
    w = json.loads(json.dumps(BY_ID["revenue-by-region"])); w["requires"][0]["object"] = "ghost"; w["nodes"][0]["params"]["dataset"] = "ghost"
    with pytest.raises(W.WorkflowError) as err:
        r.start(w, key="a")
    assert "ghost" in str(err.value) and gpu.calls == []


# -- destructive operations ------------------------------------------------------------------------------------------------
def seed_keep_and_scratch(r):
    for wid in ("keep-revenue-by-region", "keep-ticket-classifier", "revenue-by-region"):
        run(r, wid)


def test_destructive_workflow_needs_a_confirmation_of_its_plan():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    with pytest.raises(W.WorkflowError) as err:
        r.start(BY_ID["free-everything-in-vram"], key="d")
    plan = err.value.plan
    names = {o["name"] for o in plan["objects"]}
    assert names >= {"keep_revenue_by_region", "keep_category_classifier"} and all(n.startswith(("wf_", "keep_")) for n in names)
    assert plan["model"] == "Qwen/Qwen3.5-27B-FP8" and "release" not in gpu.calls and gpu.model        # asking changes nothing


def test_confirmation_is_one_use_and_bound_to_the_exact_targets():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    plan = r.plan(BY_ID["free-kept-results"])
    # something new appears that the owner never saw: the old confirmation must not cover it
    run(r, "keep-help-index")
    with pytest.raises(W.WorkflowError) as err:
        r.start(BY_ID["free-kept-results"], key="d1", confirmation=plan["token"])
    assert "changed" in str(err.value) and "release" not in gpu.calls
    fresh = err.value.plan
    e = r.start(BY_ID["free-kept-results"], key="d2", confirmation=fresh["token"], wait=True)
    assert e.state == "succeeded" and not [o for o in gpu.objects() if o.name.startswith("keep_")]
    with pytest.raises(W.WorkflowError):                                                    # the token is spent
        r.start(BY_ID["free-kept-results"], key="d3", confirmation=fresh["token"])
    with pytest.raises(W.WorkflowError):                                                    # and a made-up one is refused
        r.start(BY_ID["free-kept-results"], key="d4", confirmation="forged")


def test_expired_confirmation_is_refused():
    now = [1000.0]
    gpu = FakeGpu()
    r = W.WorkflowRunner(Session(gpu), clock=lambda: now[0])
    plan = r.plan(BY_ID["free-studio-scratch-objects"])
    now[0] += W.CONFIRMATION_TTL_S + 1
    with pytest.raises(W.WorkflowError) as err:
        r.start(BY_ID["free-studio-scratch-objects"], key="x", confirmation=plan["token"])
    assert "expired" in str(err.value)


def test_free_everything_is_scoped_notebook_data_stays_and_the_model_is_unloaded_once():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    plan = r.plan(BY_ID["free-everything-in-vram"])
    e = r.start(BY_ID["free-everything-in-vram"], key="d", confirmation=plan["token"], wait=True)
    assert e.state == "succeeded", (e.error, e.steps)
    left = {o.name for o in gpu.objects()}
    assert {"sales_raw", "sales_clean", "kb", "regions_dim"} <= left and not [n for n in left if n.startswith(("wf_", "keep_"))]
    assert gpu.timeline.count("unload") == 1 and gpu.model is None


def test_release_never_matches_an_arbitrary_prefix_or_everything():
    r, gpu = runner()
    w = json.loads(json.dumps(BY_ID["free-studio-scratch-objects"]))
    next(n for n in w["nodes"] if n["op"] == "gpu_release")["params"] = {"prefix": "sales"}
    assert any("prefix" in p for p in W.validate(w))
    next(n for n in w["nodes"] if n["op"] == "gpu_release")["params"] = {}
    plan = r.plan(w)
    assert plan["objects"] == []                                                              # empty settings match nothing, not everything


def test_free_notebook_data_workflow_removes_exactly_the_named_objects():
    r, gpu = runner()
    plan = r.plan(BY_ID["free-notebook-30-data"])
    assert {o["name"] for o in plan["objects"]} == {"sales_raw", "sales_clean", "regions_dim", "kb"}
    e = r.start(BY_ID["free-notebook-30-data"], key="n", confirmation=plan["token"], wait=True)
    assert e.state == "succeeded" and gpu.model and gpu.model_loads == 1 and not gpu.objects()


# -- runtime routes ----------------------------------------------------------------------------------------------------------
def runtime_with_session(tmp_path):
    from atalla.runtime.api import Runtime
    from atalla.runtime.workspace import Workspace
    gpu = FakeGpu()
    return Runtime(Workspace(tmp_path / "ws"), session=Session(gpu)), gpu


def test_routes_are_allowlisted_for_the_relay():
    from atalla.runtime.cloud_worker import allowed
    assert allowed("POST", "workflows/plan") and allowed("POST", "workflows/start") and allowed("GET", "workflows/status?id=abc") and allowed("POST", "workflows/cancel")
    assert not allowed("GET", "workflows/start") and not allowed("POST", "workflows/exec")


def test_routes_start_poll_and_conform_to_the_execution_contract(tmp_path):
    import time

    import jsonschema

    from atalla import contracts
    rt, gpu = runtime_with_session(tmp_path)
    started = rt.post_workflows_start({"workflow": BY_ID["revenue-by-region"], "key": "r1", "track": "online"})
    again = rt.post_workflows_start({"workflow": BY_ID["revenue-by-region"], "key": "r1", "track": "online"})
    assert again["execution_id"] == started["execution_id"]
    for _ in range(100):
        status = rt.get_workflows_status({"id": started["execution_id"]})
        if status["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert status["state"] == "succeeded"
    schema = {"$ref": "#/definitions/ExecutionStatus", "definitions": contracts.document()["definitions"]}
    jsonschema.Draft7Validator(schema).validate(json.loads(json.dumps(status)))
    assert all(isinstance(o["rows"], int) for st in status["steps"] for o in st["outputs"])      # counts only: no table rows in a status
    assert "narration" in status and status["narration"]["run_id"] == status["run_id"]
    assert rt.get_workflows_list({})["executions"][0]["execution_id"] == started["execution_id"]


def test_routes_refuse_unconfirmed_destructive_and_bad_input(tmp_path):
    from atalla.runtime.api import ChatHttpError
    rt, gpu = runtime_with_session(tmp_path)
    with pytest.raises(ChatHttpError) as err:
        rt.post_workflows_start({"workflow": BY_ID["unload-qwen-model"], "key": "u"})
    assert err.value.status == 409 and gpu.model
    with pytest.raises(ChatHttpError) as bad:
        rt.post_workflows_start({"workflow": {"schema": "x"}, "key": "u"})
    assert bad.value.status == 400
    with pytest.raises(ChatHttpError) as missing:
        rt.get_workflows_status({"id": "nope"})
    assert missing.value.status == 404
    plan = rt.post_workflows_plan({"workflow": BY_ID["unload-qwen-model"]})
    done = rt.post_workflows_start({"workflow": BY_ID["unload-qwen-model"], "key": "u2", "confirmation": plan["token"]})
    assert done["execution_id"]


def test_route_replies_conform_to_the_openapi_components(tmp_path):
    import time

    import jsonschema

    from atalla import contracts
    doc = contracts.openapi()
    check = lambda name, value: jsonschema.Draft202012Validator({"$ref": f"#/components/schemas/{name}", "components": doc["components"]}).validate(json.loads(json.dumps(value)))  # noqa: E731
    rt, gpu = runtime_with_session(tmp_path)
    check("WorkflowPlanRequest", {"workflow": BY_ID["revenue-by-region"]})
    check("WorkflowPlan", rt.post_workflows_plan({"workflow": BY_ID["free-studio-scratch-objects"]}))
    body = {"workflow": BY_ID["revenue-by-region"], "key": "oa1", "track": "online"}
    check("WorkflowStartRequest", body)
    started = rt.post_workflows_start(body)
    check("ExecutionStatus", started)
    time.sleep(0.3)
    check("ExecutionList", rt.get_workflows_list({}))
    check("ExecutionStatus", rt.post_workflows_cancel({"id": started["execution_id"]}))
    check("ExecutionCancelRequest", {"id": started["execution_id"]})


# -- P0 2.2: the confirmation covers exactly the objects the owner saw, even if the world changes while the workflow queues ---------------------
def queue_confirmed_free(r, gpu, wid="free-kept-results", key="q"):
    """Confirm the plan, then hold the GPU slot so the destructive execution waits in the queue."""
    plan = r.plan(BY_ID[wid])
    r._gpu.acquire()
    execution = r.start(BY_ID[wid], key=key, confirmation=plan["token"])
    return plan, execution


def finish(r, execution):
    r._gpu.release()
    assert execution.done.wait(10)


def test_an_object_created_while_queued_is_never_released():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    _, execution = queue_confirmed_free(r, gpu)
    newcomer = gpu._add("keep_made_while_waiting", [{"x": 1}], "frame")      # same prefix, created after the owner looked
    finish(r, execution)
    assert execution.state == "failed" and "stale" in execution.error and newcomer in gpu.meta
    assert [o for o in gpu.objects() if o.name.startswith("keep_")], "nothing may have been released by a stale plan"
    assert "release" not in gpu.calls


def test_an_empty_confirmed_plan_releases_nothing_that_appears_later():
    r, gpu = runner()
    plan, execution = queue_confirmed_free(r, gpu)                           # nothing matches yet
    assert plan["objects"] == []
    appears = gpu._add("keep_late", [{"x": 1}], "frame")
    finish(r, execution)
    assert appears in gpu.meta and execution.state == "failed"


def test_a_replaced_version_or_changed_model_or_session_invalidates_the_plan():
    for change in ("version", "model", "session"):
        r, gpu = runner()
        seed_keep_and_scratch(r)
        _, execution = queue_confirmed_free(r, gpu, wid="free-everything-in-vram" if change == "model" else "free-kept-results", key=f"q-{change}")
        before = {o.id for o in gpu.objects()}
        if change == "version":
            victim = next(o for o in gpu.objects() if o.name.startswith("keep_"))
            gpu.meta[victim.id]["version"] += 1
        elif change == "model":
            gpu.model = {"model_id": "other/model", "pid": 2}
        else:
            gpu.session_id = "ses-replacement"
        finish(r, execution)
        assert execution.state == "failed" and "stale" in execution.error, change
        assert {o.id for o in gpu.objects()} == before and "release" not in gpu.calls, change


def test_model_unload_needs_the_confirmed_model_and_double_confirmation_is_refused():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    plan = r.plan(BY_ID["free-everything-in-vram"])
    first = r.start(BY_ID["free-everything-in-vram"], key="a", confirmation=plan["token"], wait=True)
    assert first.state == "succeeded"
    with pytest.raises(W.WorkflowError):                                     # the same token a second time, even with a new key
        r.start(BY_ID["free-everything-in-vram"], key="b", confirmation=plan["token"])


def test_parallel_starts_with_one_token_confirm_only_one():
    r, gpu = runner()
    seed_keep_and_scratch(r)
    plan = r.plan(BY_ID["free-kept-results"])
    results = []
    def go(i):
        try:
            results.append(r.start(BY_ID["free-kept-results"], key=f"p{i}", confirmation=plan["token"], wait=True).state)
        except W.WorkflowError:
            results.append("refused")
    threads = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    [t.start() for t in threads]; [t.join(10) for t in threads]
    assert sorted(results).count("succeeded") == 1 and results.count("refused") == 3


# -- P0 2.6: reusing an existing result returns the same measured values, never lost evidence --------------------------------------------------
def aggregate_evidence(execution):
    return next(e["data"] for e in execution.evidence if e["op"] == "aggregate")


def test_reusing_an_existing_aggregate_returns_the_same_measured_rows_for_a_distinct_key():
    r, gpu = runner()
    first = r.start(BY_ID["keep-revenue-by-region"], key="a", wait=True, reuse="existing")
    second = r.start(BY_ID["keep-revenue-by-region"], key="b", wait=True, reuse="existing")
    one, two = aggregate_evidence(first), aggregate_evidence(second)
    assert one["rows"] and two["rows"] == one["rows"] and two["rows_source"] == "saved" and two["object"]["id"] == one["object"]["id"]
    assert gpu.calls.count("aggregate") == 1                                 # nothing was recomputed


def test_absent_evidence_is_reported_as_absent_not_as_an_empty_result():
    r, gpu = runner()
    r.start(BY_ID["keep-revenue-by-region"], key="a", wait=True, reuse="existing")
    r._saved_rows.clear()                                                     # the remembered rows are gone (for example evicted)
    evidence = aggregate_evidence(r.start(BY_ID["keep-revenue-by-region"], key="b", wait=True, reuse="existing"))
    assert evidence["rows"] == [] and evidence["rows_source"] == "none" and evidence["rows_complete"] is False
    assert gpu.calls.count("aggregate") == 1


def test_a_key_reused_with_a_different_workflow_is_rejected_and_the_same_spec_returns_the_same_execution():
    r, gpu = runner()
    first = r.start(BY_ID["revenue-by-region"], key="shared", wait=True)
    with pytest.raises(W.WorkflowError, match="different workflow"):
        r.start(BY_ID["keep-revenue-by-region"], key="shared")
    assert r.start(BY_ID["revenue-by-region"], key="shared") is first          # same key and spec: the same execution, nothing runs twice
    assert gpu.calls.count("aggregate") == 1


def _race(r, specs, key):
    """Start `specs` at once on one key; every start reaches the final decision together (the object listing is the barrier)."""
    barrier = threading.Barrier(len(specs))
    real = r.session.objects
    def gated():
        try:
            barrier.wait(timeout=5)
        except threading.BrokenBarrierError:
            pass
        return real()
    r.session.objects = gated
    results = [None] * len(specs)
    def go(i, wid):
        try:
            results[i] = r.start(BY_ID[wid], key=key, wait=False)
        except W.WorkflowError as error:
            results[i] = error
    threads = [threading.Thread(target=go, args=(i, w)) for i, w in enumerate(specs)]
    [t.start() for t in threads]; [t.join(10) for t in threads]
    return results


def test_two_different_specs_racing_on_one_unused_key_start_only_one():
    r, _ = runner()
    a, b = ANALYZE[0], ANALYZE[1]
    results = _race(r, [a, b], "shared-key")
    started = [x for x in results if isinstance(x, W.Execution)]
    refused = [x for x in results if isinstance(x, W.WorkflowError)]
    assert len(started) == 1 and len(refused) == 1 and "different workflow" in str(refused[0])
    assert len(r.list()) == 1
    started[0].done.wait(10)


def test_the_same_spec_racing_on_one_key_returns_one_execution():
    r, _ = runner()
    results = _race(r, [ANALYZE[0], ANALYZE[0]], "same-key")
    assert all(isinstance(x, W.Execution) for x in results) and results[0] is results[1] and len(r.list()) == 1
    results[0].done.wait(10)
