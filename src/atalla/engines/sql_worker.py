"""Worker entry point: reads one JSON request on stdin, writes JSON on stdout."""

import datetime
import decimal
import json
import sys

from .duckdb_sql import connect

MAX_OUTPUT_BYTES = 8_000_000


def _json(value):
    if isinstance(value, (datetime.date, datetime.time, decimal.Decimal, bytes)):
        return str(value)
    return str(value)


def _clean(value):
    """JSON has no NaN or Infinity; send them as text."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return str(value)
    return value


def run(request: dict) -> dict:
    connection = connect(request["tables"], request["memory_mb"])
    sql, limit = request["sql"], request["max_rows"]
    if request.get("export_path"):
        import pyarrow.parquet

        table = connection.execute(sql).to_arrow_table()
        pyarrow.parquet.write_table(table, request["export_path"])
        return {"rows_written": table.num_rows, "backend": "duckdb-cpu"}
    cursor = connection.execute(sql)
    columns = [{"name": d[0], "dtype": str(d[1])} for d in cursor.description]
    rows = cursor.fetchmany(limit + 1)
    return {
        "columns": columns,
        "rows": [[_clean(v) for v in r] for r in rows[:limit]],
        "truncated": len(rows) > limit,
        "backend": "duckdb-cpu",
    }


def main() -> None:
    try:
        result = run(json.load(sys.stdin))
        text = json.dumps(result, default=_json)
        if len(text) > MAX_OUTPUT_BYTES:
            text = json.dumps({"error": "result is too large; select fewer rows or columns"})
    except Exception as error:  # report any engine failure to the parent
        text = json.dumps({"error": f"{type(error).__name__}: {error}"})
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
