import json
import os
import subprocess
import sys

from conftest import ROOT, spec_for


def run(*args, cwd=None):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=cwd, env=env)


def test_import_loads_no_gpu_library():
    result = run("-c", "import sys, atalla, atalla.cli, atalla.runtime.local_api;"
                 "print([m for m in ('cudf','cuml','cupy','cuvs','rmm','torch') if m in sys.modules])")
    assert result.stdout.strip() == "[]", result.stderr


def test_capabilities_disabled_in_cpu_mode():
    from atalla.capabilities import registry

    found = registry(smoke_test=True)
    assert found["cudf"]["status"] == "DISABLED"
    assert found["polars"]["status"] == "AVAILABLE"


def test_cli_commands_and_exit_codes(tickets):
    cli = lambda *a: run("-m", "atalla", *a, cwd=tickets)
    assert cli("doctor", "--json").returncode == 0
    profile = json.loads(cli("dataset", "profile", "t.csv", "--json").stdout)
    assert profile["rows"] == 5 and profile["duplicate_rows"] == 1
    assert cli("dataset", "validate", "t.csv", "--not-null", "score").returncode == 1
    result = cli("dataset", "deduplicate", "t.csv", "-o", "d.parquet", "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["final_rows"] == 4
    query = cli("sql", "query", "select count(*) from t", "-t", "t=t.csv", "--json")
    assert json.loads(query.stdout)["rows"] == [[5]], query.stderr
    refused = cli("sql", "query", "drop table t", "-t", "t=t.csv")
    assert refused.returncode == 3 and "refused" in refused.stderr
    (tickets / "bad.json").write_text(json.dumps(spec_for(("x", "nope", {}))))
    invalid = cli("pipeline", "validate", "bad.json")
    assert invalid.returncode == 2 and "unsupported operation" in invalid.stderr
