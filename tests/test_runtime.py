import base64
import json
import threading
import urllib.error
import urllib.request

import pytest

from atalla.runtime.local_api import create_server
from conftest import spec_for


@pytest.fixture
def api(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web/index.html").write_text("<h1>studio</h1>")
    (tmp_path / "web/app").mkdir()
    (tmp_path / "web/app/sql.html").write_text("sql")
    (tmp_path / "web/app.html").write_text("app")
    server, guard = create_server(tmp_path / "ws", 0, str(tmp_path / "web"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None, token=guard.token, headers=None):
        request = urllib.request.Request(base + path, headers={
            "Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {}),
            **(headers or {})})
        if body is not None:
            request.data = json.dumps(body).encode()
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
                return response.status, json.loads(data) if path.startswith("/api") else data
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    call.base = base
    yield call
    server.shutdown()
    server.server_close()


def upload(api, name, text):
    return api("/api/datasets/upload",
               {"name": name, "content_base64": base64.b64encode(text.encode()).decode()})


def test_authentication_host_and_origin(api):
    assert api("/api/health")[0] == 200
    assert api("/api/health", token=None)[0] == 401
    assert api("/api/health", token="wrong")[0] == 401
    assert api("/api/projects", {"name": "x"}, token=None)[0] == 401
    assert api("/api/health", headers={"Host": "evil.example"})[0] == 403
    assert api("/api/health", headers={"Origin": "https://evil.example"})[0] == 403
    status, _ = api("/api/projects", {"name": "x"}, headers={"Content-Type": "text/plain"})
    assert status == 415
    assert api("/", token=None) == (200, b"<h1>studio</h1>")
    assert api("/app", token=None) == (200, b"app")
    assert api("/app/sql", token=None) == (200, b"sql")
    assert api("/..%2f..%2fetc/passwd", token=None)[0] == 404
    assert api("/api/__class__")[0] == 404


def test_dataset_query_pipeline_and_review(api):
    csv = "id,message\n1,hello a@b.com\n1,hello a@b.com\n2,bye\n"
    status, dataset = upload(api, "demo.csv", csv)
    assert status == 200 and dataset["id"] == "demo"
    assert upload(api, "demo.csv", csv)[0] == 400
    assert upload(api, "../evil.csv", csv)[0] == 403
    preview = api("/api/datasets/preview?id=demo&limit=2")[1]
    assert len(preview["rows"]) == 2 and preview["has_more"]
    assert api("/api/datasets/profile?id=demo")[1]["duplicate_rows"] == 1
    assert api("/api/quality?id=demo&text=message")[1]["pii_candidates"] == {"EMAIL": 2}

    status, result = api("/api/sql/query", {"sql": "select count(*) n from demo", "export_name": "n.parquet"})
    assert status == 200, result
    assert result["export"] == "exports/n.parquet"
    assert api("/api/sql/query", {"sql": "drop table demo"})[0] == 403
    assert api("/api/sql/query", {"sql": "select * from read_csv('/etc/hostname')"})[0] == 400
    assert api("/api/sql/history")[1][0]["status"] == "failed"

    spec = spec_for(("d", "dedupe_exact", {}), ("r", "route_review", {}),
                    ("e", "export", {"path": "exports/out.parquet"}), path="datasets/demo.csv")
    assert api("/api/pipelines/validate", {"spec": spec})[1]["valid"]
    assert api("/api/pipelines/plan", {"spec": spec})[1]["runnable"]
    status, run = api("/api/pipelines/run", {"spec": spec})
    assert status == 200, run
    assert run["final_rows"] == 1 and run["review_required"] == 1
    assert api("/api/runs")[1][0]["run_id"] == run["run_id"]
    item = api(f"/api/review?run={run['run_id']}")[1][0]
    decided = api("/api/review/decide", {"run_id": run["run_id"], "node_id": item["node_id"],
                                         "row_id": item["row_id"], "decision": "accept"})[1]
    assert decided["accepted"] == 1
    assert api("/api/review?run=..%2F..")[0] == 403
    request = urllib.request.Request(f"{api.base}/api/download?path=datasets/demo.csv")
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(request)
    assert api("/api/datasets/delete", {"id": "demo"})[0] == 403


def test_projects_and_pipeline_revisions(api):
    project = api("/api/projects", {"name": "Pilot"})[1]
    archived = api("/api/projects", {"id": project["id"], "archived": True})[1]
    assert archived["archived"] and archived["name"] == "Pilot" and archived["owner"] == "local"
    spec = spec_for()
    assert api("/api/pipelines/save", {"spec": spec, "layout": {"load": [1, 2]}})[1]["revision"] == 1
    assert api("/api/pipelines/save", {"spec": spec})[1]["revision"] == 2


def test_pipeline_revisions_are_versioned_idempotent_and_refuse_stale_saves(api):
    spec = spec_for()
    first = api("/api/pipelines/save", {"spec": spec, "expected_revision": 0, "request_id": "sug-0001"})
    assert first[0] == 200 and first[1]["revision"] == 1 and len(first[1]["spec_sha256"]) == 64
    replay = api("/api/pipelines/save", {"spec": spec, "expected_revision": 0, "request_id": "sug-0001"})
    assert replay[0] == 200 and replay[1]["revision"] == 1  # a replay writes nothing and does not conflict
    second = api("/api/pipelines/save", {"spec": spec, "expected_revision": 1, "request_id": "sug-0002"})
    assert second[1]["revision"] == 2 and second[1]["parent_revision"] == 1
    stale = api("/api/pipelines/save", {"spec": spec, "expected_revision": 1, "request_id": "sug-0003"})
    assert stale[0] == 409 and "stale revision" in stale[1]["error"]
    assert [h["revision"] for h in api(f"/api/pipelines/history?id={spec['pipeline_id']}")[1]] == [2, 1]
    assert api(f"/api/pipelines/revision?id={spec['pipeline_id']}&revision=1")[1]["spec"] == spec
    assert api(f"/api/pipelines/revision?id={spec['pipeline_id']}&revision=9")[0] == 400
    for bad in ({"expected_revision": -1}, {"expected_revision": True}, {"expected_revision": "1"}, {"request_id": 5}, {"request_id": "../x"}):
        assert api("/api/pipelines/save", {"spec": spec, **bad})[0] in (400, 403)
    assert api("/api/pipelines/history?id=..%2Fx")[0] in (400, 403)


def test_pipeline_save_without_new_fields_keeps_the_old_behaviour(api):
    spec = spec_for()
    assert api("/api/pipelines/save", {"spec": spec})[1]["revision"] == 1
    assert api("/api/pipelines/save", {"spec": spec})[1]["revision"] == 2


def test_saving_a_pipeline_refuses_paths_outside_the_workspace_and_unknown_rules(api):
    base = spec_for()
    bad_dataset = {**base, "datasets": [{**base["datasets"][0], "path": "../../etc/passwd"}]}
    assert api("/api/pipelines/save", {"spec": bad_dataset})[0] == 422
    assert api("/api/pipelines/save", {"spec": {**base, "validation_rules": [{"column": "a", "rule": "drop_table"}]}})[0] == 422
    assert api("/api/pipelines/history?id=" + base["pipeline_id"])[1] == []   # nothing was stored
