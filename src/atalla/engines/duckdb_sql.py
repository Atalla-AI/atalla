"""Restricted DuckDB execution, in-process or in a killable worker process.

Restrictions: read-only single statement, only declared files readable, no
extension install/load, locked configuration, memory/row/time limits. This is
defence in depth, not an OS sandbox: do not expose it to untrusted networks.
"""

import json
import subprocess
import sys
import threading
from pathlib import Path

from ..exceptions import ExecutionError
from ..security.sql_policy import check_read_only

READERS = {"csv": "read_csv", "jsonl": "read_ndjson", "parquet": "read_parquet"}


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def connect(tables: dict[str, tuple[str, str]], memory_mb: int, arrow: dict | None = None):
    """``tables`` maps a view name to ``(path, format)``."""
    import duckdb

    connection = duckdb.connect(config={
        "memory_limit": f"{memory_mb}MB", "threads": 2,
        "autoinstall_known_extensions": False, "autoload_known_extensions": False,
    })
    allowed = [p for p, _ in tables.values()]
    if allowed:
        connection.execute(f"SET allowed_paths=[{', '.join(map(_quote, allowed))}]")
    connection.execute("SET enable_external_access=false")
    for name, (path, fmt) in tables.items():
        if not name.isidentifier():
            raise ExecutionError(f"invalid table name {name!r}")
        if fmt not in READERS:
            raise ExecutionError(f"SQL supports {sorted(READERS)}; convert {name!r} to Parquet")
        connection.execute(f'CREATE VIEW "{name}" AS SELECT * FROM {READERS[fmt]}({_quote(path)})')
    for name, table in (arrow or {}).items():
        connection.register(name, table)
    connection.execute("SET lock_configuration=true")
    return connection


def run_on_arrow(sql: str, table, memory_mb: int, timeout: int):
    """Run a screened query over one Arrow table named ``input``."""
    sql = check_read_only(sql)
    connection = connect({}, memory_mb, arrow={"input": table})
    timer = threading.Timer(timeout, connection.interrupt)
    timer.start()
    try:
        return connection.execute(sql).to_arrow_table()
    except Exception as error:  # duckdb raises many subclasses
        raise ExecutionError(f"SQL failed: {error}") from error
    finally:
        timer.cancel()
        connection.close()


def start_worker(request: dict) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", "atalla.engines.sql_worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=_worker_env(),
    )
    process.stdin.write(json.dumps(request))
    process.stdin.close()
    process.stdin = None
    return process


def _worker_env() -> dict:
    import os

    package_root = str(Path(__file__).resolve().parents[2])
    keep = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "TMPDIR"}}
    existing = os.environ.get("PYTHONPATH", "")
    keep["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, existing) if p)
    keep["CUDA_VISIBLE_DEVICES"] = ""
    return keep


def finish_worker(process: subprocess.Popen, timeout: int) -> dict:
    try:
        output, errors = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise ExecutionError(f"query exceeded {timeout}s and was stopped") from None
    if process.returncode < 0:
        raise ExecutionError("query was cancelled")
    if process.returncode:
        raise ExecutionError(errors.strip().splitlines()[-1] if errors.strip() else "query failed")
    result = json.loads(output)
    if "error" in result:
        raise ExecutionError(result["error"])
    return result


def query(sql: str, tables: dict[str, tuple[str, str]], *, max_rows: int = 1000,
          timeout: int = 60, memory_mb: int = 1024, export_path: str | None = None) -> dict:
    """Run ``sql`` in a worker process and return columns, rows and the backend used."""
    request = {"sql": check_read_only(sql), "tables": tables, "max_rows": max_rows,
               "memory_mb": memory_mb, "export_path": export_path}
    return finish_worker(start_worker(request), timeout)
