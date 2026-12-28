"""The generated contract file is current, and what the SDK really emits conforms to it (so Studio's generated validators accept real answers)."""
import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

import atalla
from atalla import contracts
from atalla.inference import transport
from atalla.tracking import sync

ROOT = Path(__file__).resolve().parents[1]


def validator(name):
    document = contracts.document()
    return jsonschema.Draft7Validator({"$ref": f"#/definitions/{name}", "definitions": document["definitions"]})


def test_committed_file_is_generated_from_python():
    assert (ROOT / "schemas" / "contracts.json").read_text() == contracts.render()
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_contracts.py"), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_real_tracking_outputs_conform(tmp_path, monkeypatch):
    monkeypatch.setenv("ATALLA_RUNS_DIR", str(tmp_path))
    run = atalla.init("p", id="c1", mode="online")
    run.log({"revenue_cents": 2**60}, step=1)
    run._emit("operation", {"method": "aggregate", "ok": True, "seconds": 0.1, "inputs": [{"id": "h"}], "outputs": [{"id": "h2", "name": "k", "version": 1, "kind": "frame", "rows": 2**58}]})
    run.log_table("t", ["a"], [[1]])
    run.finish()
    validator("RunList").validate(sync.list_runs(tmp_path))
    batch = sync.read_batch(tmp_path, "p", "c1")
    validator("RunBatch").validate(batch)
    for event in batch["events"]:
        validator("RunEvent").validate(event)
    validator("AckReply").validate(sync.acknowledge(tmp_path, "p", "c1", 3))
    assert batch["events"][0]["data"]["revenue_cents"] == {"$int64": str(2**60)}


def test_contract_rejects_malformed_tracking_payloads():
    assert list(validator("RunEvent").iter_errors({"seq": 0}))
    assert list(validator("RunEvent").iter_errors({"seq": 1, "event_id": "e", "kind": "k", "ts": "t", "sha256": "xyz", "projection": "atalla.projection/2", "data": None}))
    assert list(validator("WireInt").iter_errors({"$int64": "12x"}))
    assert not list(validator("WireInt").iter_errors({"$int64": "-9223372036854775808"}))


def test_chat_frames_conform():
    def payload(raw: bytes):
        event, data = raw.decode().strip().split("\n")
        return event.split(": ", 1)[1], json.loads(data.split(": ", 1)[1])
    names = {"status": "ChatStatusEvent", "delta": "ChatDeltaEvent", "proposal": "ChatProposalEvent", "error": "ChatErrorEvent", "done": "ChatDoneEvent"}
    samples = [("status", {"state": "GENERATING", "request_id": "r", "provenance": "UNVERIFIED", "backend": "vllm"}), ("delta", {"request_id": "r", "index": 0, "text": "hi", "provenance": "UNVERIFIED"}),
               ("proposal", {"request_id": "r", "proposal": {"a": 1}, "provenance": "UNVERIFIED"}), ("error", {"request_id": "r", "code": "ENGINE_UNAVAILABLE", "message": "x"}),
               ("done", {"request_id": "r", "finish": "stop", "tokens": None, "chunks": 3, "provenance": "UNVERIFIED"})]
    for seq, (event, data) in enumerate(samples):
        name, body = payload(transport.frame(event, seq, **data))
        validator(names[name]).validate(body)


def test_workflow_contract_accepts_the_shipped_samples():
    samples = json.loads((ROOT.parent / "atalla-studio" / "src" / "lib" / "generated" / "workflows.json").read_text()) if (ROOT.parent / "atalla-studio").exists() else []
    if not samples:
        pytest.skip("Studio checkout not present")
    assert len(samples) >= 19
    for workflow in samples:
        validator("Workflow").validate(workflow)


def test_operations_come_from_the_registry_export():
    from atalla.core.registry import OPERATIONS
    exported = json.loads((ROOT / "schemas" / "operations.json").read_text())["operations"]
    assert sorted(o["name"] for o in exported) == sorted(OPERATIONS)


# -- runtime OpenAPI ------------------------------------------------------------------------------------------------------------------
def test_openapi_lists_exactly_the_runtime_handlers_and_the_relay_allowlist():
    from atalla.runtime import cloud_worker
    from atalla.runtime.api import Runtime
    handlers = {(n.split("_", 1)[0].upper(), n.split("_", 1)[1]) for n in dir(Runtime) if n.startswith(("get_", "post_"))}
    listed = {(m, r.replace("/", "_").replace("-", "_")) for (m, r) in contracts.ROUTES}
    assert handlers | {("POST", "chat_stream"), ("GET", "download")} == listed, handlers ^ listed
    for (method, route), (_, _, remote) in contracts.ROUTES.items():
        assert cloud_worker.allowed(method, route) == (remote != "excluded"), route


def test_openapi_is_valid_and_every_ref_resolves():
    import json
    import re
    doc = contracts.openapi()
    text = json.dumps(doc)
    for ref in set(re.findall(r'#/components/schemas/(\w+)', text)):
        assert ref in doc["components"]["schemas"], ref
    assert "#/definitions" not in text and doc["openapi"].startswith("3.1")
    try:
        import openapi_spec_validator
    except ImportError:
        return
    openapi_spec_validator.validate(doc)


def test_typed_routes_validate_real_runtime_replies(tmp_path):
    import jsonschema
    from atalla.runtime.api import Runtime
    from atalla.runtime.workspace import Workspace
    doc = contracts.openapi()
    schema = {"$ref": "#/components/schemas/HealthReply", "components": doc["components"]}
    jsonschema.Draft202012Validator(schema).validate(Runtime(Workspace(tmp_path)).get_health({}))
    for (method, route), (request, response, _) in contracts.ROUTES.items():
        op = doc["paths"][f"/api/{route}"][method.lower()]
        assert op["x-atalla-typed"] == bool(request or response)
    assert sum(1 for v in contracts.ROUTES.values() if v[0] or v[1]) >= 9


def test_openapi_committed_file_is_generated():
    from pathlib import Path
    assert (Path(__file__).resolve().parents[1] / "schemas" / "runtime-openapi.json").read_text() == contracts.render_openapi()


def test_openapi_query_parameters_match_what_the_handlers_actually_read():
    """Every query[...] (required) and query.get(...) (optional) in a GET handler is documented, with the right requiredness, and nothing else is."""
    import re
    from atalla.runtime import api
    source = Path(api.__file__).read_text()
    spec = contracts.openapi()
    for match in re.finditer(r"    def (get_\w+)\(self, query\):(.*?)(?=\n    def |\nclass |\Z)", source, re.S):
        name = match.group(1)[4:]
        route = next((r for (m, r) in contracts.ROUTES if m == "GET" and r.replace("/", "_").replace("-", "_") == name), None)
        if route is None:
            continue
        gets = set(re.findall(r'query\.get\(\s*"(\w+)"', match.group(2)))
        required = set(re.findall(r'query\["(\w+)"\]', match.group(2))) - gets      # a read guarded by query.get(...) is optional
        optional = gets
        documented = {p["name"]: p["required"] for p in spec["paths"][f"/api/{route}"]["get"].get("parameters", [])}
        assert {n for n, r in documented.items() if r} >= required, route
        assert set(documented) == required | optional | ({"path"} if route == "download" else set()), route
    events = {p["name"]: p for p in spec["paths"]["/api/tracking/events"]["get"]["parameters"]}
    assert events["project"]["required"] and events["run"]["required"] and not events["after"]["required"] and events["limit"]["schema"]["default"] == 200
    assert {p["name"] for p in spec["paths"]["/api/workflows/status"]["get"]["parameters"]} == {"id"}
