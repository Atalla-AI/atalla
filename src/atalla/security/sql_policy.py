"""First-line SQL screening. This is NOT the sandbox: see engines/duckdb_sql.py."""

import sqlglot
from sqlglot import exp

from ..exceptions import SecurityError


def check_read_only(sql: str, max_length: int = 20_000) -> str:
    """Accept exactly one read-only query (SELECT, set operation or CTE)."""
    if len(sql) > max_length:
        raise SecurityError(f"query is longer than {max_length} characters")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.SqlglotError as error:
        raise SecurityError(f"query could not be parsed: {error}") from error
    if len(statements) != 1:
        raise SecurityError("exactly one SQL statement is allowed")
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        raise SecurityError("only SELECT queries are allowed")
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command)
    if next(statement.find_all(*forbidden), None) is not None:
        raise SecurityError("data modification and commands are not allowed")
    return sql.strip().rstrip(";")
