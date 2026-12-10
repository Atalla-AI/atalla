"""EXPERIMENTAL Sirius GPU SQL (DuckDB >= 2.0.1 core extension).

Sirius falls back to the CPU silently, so callers must read ``status()`` and
must not describe a query as GPU-executed on the strength of loading alone.
Run only inside an authorized GPU environment (see the notebooks).
"""

from ..config import cpu_only
from ..exceptions import EngineUnavailableError

MINIMUM_DUCKDB = (2, 0, 1)


def check_version() -> str:
    import duckdb

    version = tuple(int(p) for p in duckdb.__version__.split(".")[:3] if p.isdigit())
    if version < MINIMUM_DUCKDB:
        raise EngineUnavailableError(f"Sirius needs DuckDB >= 2.0.1, found {duckdb.__version__}")
    return duckdb.__version__


def load(connection) -> dict:
    """Install and load the official extension and return ``sirius_status()``."""
    if cpu_only():
        raise EngineUnavailableError("CPU-only mode is set")
    check_version()
    for statement in ("INSTALL httpfs", "LOAD httpfs", "INSTALL sirius", "LOAD sirius"):
        connection.execute(statement)
    return status(connection)


def status(connection) -> dict:
    cursor = connection.execute("SELECT * FROM sirius_status()")
    return dict(zip([d[0] for d in cursor.description], cursor.fetchone()))
