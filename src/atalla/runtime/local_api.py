"""The local Atalla runtime: a loopback HTTP API plus the static Studio build.

Only the routes below exist. There is no shell or Python evaluation endpoint.
"""

import base64
import binascii
import json
import mimetypes
import subprocess
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..capabilities import registry
from ..core import graph, planner
from ..core.registry import OPERATIONS
from ..datasets import ingestion, profiling
from ..engines import duckdb_sql
from ..exceptions import AtallaError, PipelineValidationError, SecurityError
from ..integrations import marimo as marimo_export
from ..quality.assess import assess
from ..security.paths import resolve_within
from ..transforms import tabular
from .permissions import Guard
from .workspace import Workspace

MAX_BODY = 28_000_000
SQL_TIMEOUT = 60


class Runtime:
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.queries: dict[str, subprocess.Popen] = {}
        self.history: list[dict] = []
        self.jobs = threading.BoundedSemaphore(1)
        self.sql_slots = threading.BoundedSemaphore(2)
        self.lock = threading.Lock()

    # GET -------------------------------------------------------------
    def get_health(self, query):
        from .. import __version__

        return {"status": "ok", "version": __version__, "mode": "local"}

    def get_capabilities(self, query):
        return registry()

    def get_operations(self, query):
        return [o.describe() for o in OPERATIONS.values()]

    def get_datasets(self, query):
        return self.workspace.datasets()

    def get_datasets_preview(self, query):
        item = self.workspace.dataset(query["id"])
        offset = max(0, int(query.get("offset", 0)))
        limit = min(500, max(1, int(query.get("limit", 50))))
        path = self.workspace.path(item["path"])
        frame = ingestion.scan(path)
        schema = frame.collect_schema()
        if query.get("column"):
            column, op = query["column"], query.get("op", "contains")
            if column not in schema:
                raise AtallaError("unknown column")
            value = query.get("value")
            if value is not None and schema[column].is_numeric():
                value = float(value)
            frame = frame.filter(tabular.predicate(column, op, value))
        page = frame.slice(offset, limit + 1).collect()
        rows = json.loads(page.head(limit).write_json())
        return {"dataset": item, "columns": [{"name": n, "dtype": str(t)} for n, t in schema.items()],
                "rows": rows, "offset": offset, "has_more": page.height > limit}

    def get_datasets_profile(self, query):
        item = self.workspace.dataset(query["id"])
        path = self.workspace.path(item["path"])
        result = profiling.profile(ingestion.read(path))
        from ..artifacts.manifest import sha256_file

        return {**result, "dataset": item, "sha256": sha256_file(path)}

    def get_quality(self, query):
        return assess(self.workspace.dataset_path(query["id"]),
                      query.get("label") or None, query.get("text") or None)

    def get_projects(self, query):
        return self.workspace.projects()

    def get_pipelines(self, query):
        return self.workspace.pipelines()

    def get_runs(self, query):
        return self.workspace.runs()

    def get_report(self, query):
        return self.workspace.report(query["run"])

    def get_review(self, query):
        return self.workspace.review(query["run"])

    def get_sql_history(self, query):
        return self.history[-50:][::-1]

    # POST ------------------------------------------------------------
    def post_datasets_upload(self, body):
        try:
            content = base64.b64decode(body["content_base64"], validate=True)
        except (binascii.Error, ValueError):
            raise AtallaError("upload content is not valid base64") from None
        return self.workspace.add_dataset(body["name"], content)

    def post_datasets_delete(self, body):
        if body.get("confirm") is not True:
            raise SecurityError("deleting a dataset needs confirm: true")
        self.workspace.delete_dataset(body["id"])
        return {"deleted": body["id"]}

    def post_projects(self, body):
        return self.workspace.save_project(body)

    def post_pipelines_save(self, body):
        graph.parse(body["spec"])
        return self.workspace.save_pipeline(body["spec"], body.get("layout"))

    def post_pipelines_validate(self, body):
        return {"valid": True, "order": graph.validate(graph.parse(body["spec"]))}

    def post_pipelines_plan(self, body):
        return planner.plan(body["spec"], self.workspace.root)

    def post_pipelines_export_marimo(self, body):
        return {"source": marimo_export.export(body["spec"])}

    def post_pipelines_run(self, body):
        spec = graph.parse(body["spec"])
        graph.validate(spec)
        if not self.jobs.acquire(blocking=False):
            raise AtallaError("another pipeline is running")
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "atalla.runtime.run_worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=duckdb_sql._worker_env(),
            )
            request = json.dumps({"spec": spec.model_dump(), "workspace": str(self.workspace.root)})
            try:
                output, _ = process.communicate(request, timeout=min(spec.resources.timeout_seconds, 1800))
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise AtallaError("pipeline exceeded its time limit and was stopped") from None
            if process.returncode:
                raise AtallaError("pipeline worker stopped unexpectedly (possibly out of memory)")
            result = json.loads(output)
        finally:
            self.jobs.release()
        if "error" in result:
            raise AtallaError(result["error"])
        return result

    def post_sql_query(self, body):
        sql = duckdb_sql.check_read_only(str(body["sql"]))
        query_id = str(body.get("query_id") or id(body))
        export = None
        if body.get("export_name"):
            export = self.workspace.path(f"exports/{Path(str(body['export_name'])).name}")
            if export.suffix != ".parquet" or export.exists():
                raise AtallaError("export needs a new file name ending in .parquet")
        request = {"sql": sql, "tables": self.workspace.sql_tables(), "memory_mb": 1024,
                   "max_rows": min(5000, int(body.get("max_rows", 500))),
                   "export_path": str(export) if export else None}
        if not self.sql_slots.acquire(blocking=False):
            raise AtallaError("too many queries are running")
        entry = {"sql": sql, "status": "failed"}
        try:
            process = duckdb_sql.start_worker(request)
            with self.lock:
                self.queries[query_id] = process
            result = duckdb_sql.finish_worker(process, SQL_TIMEOUT)
            entry["status"] = "ok"
        finally:
            with self.lock:
                self.queries.pop(query_id, None)
            self.sql_slots.release()
            self.history.append(entry)
            del self.history[:-100]
        if export:
            result["export"] = export.relative_to(self.workspace.root).as_posix()
        return result

    def post_sql_cancel(self, body):
        with self.lock:
            process = self.queries.get(str(body["query_id"]))
        if process:
            process.kill()
        return {"cancelled": bool(process)}

    def post_review_decide(self, body):
        return self.workspace.decide(body["run_id"], body["node_id"], body["row_id"], body["decision"])


def make_handler(runtime: Runtime, guard: Guard, static: Path | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "atalla-runtime"
        timeout = 60

        def log_message(self, format, *args):  # keep paths and tokens out of logs
            pass

        def _send(self, status, body: bytes, content_type: str, extra=()):
            self.send_response(status)
            origin = self.headers.get("Origin")
            if origin and origin in guard.origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Vary", "Origin")
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, value):
            self._send(status, json.dumps(value, default=str).encode(), "application/json")

        def _error(self, status, message, problems=None):
            self.close_connection = True
            self._json(status, {"error": message, "problems": problems or [message]})

        def _gate(self) -> bool:
            if not guard.check_host(self.headers.get("Host")):
                self._error(HTTPStatus.FORBIDDEN, "unrecognized Host header")
            elif not guard.check_origin(self.headers.get("Origin")):
                self._error(HTTPStatus.FORBIDDEN, "origin not allowed")
            elif not guard.allow():
                self._error(HTTPStatus.TOO_MANY_REQUESTS, "rate limit")
            else:
                return True
            return False

        def do_OPTIONS(self):
            if self._gate():
                self._send(HTTPStatus.NO_CONTENT, b"", "text/plain")

        def do_GET(self):
            if not self._gate():
                return
            url = urlsplit(self.path)
            if url.path.startswith("/api/"):
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                if url.path == "/api/download":
                    self._authorized(lambda: self._download(query))
                else:
                    self._authorized(lambda: self._dispatch("get", url.path, query))
            else:
                self._static(url.path)

        def do_POST(self):
            if not self._gate():
                return
            if not guard.check_token(self.headers.get("Authorization")):
                return self._error(HTTPStatus.UNAUTHORIZED, "missing or invalid session token")
            if (self.headers.get("Content-Type") or "").split(";")[0] != "application/json":
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
            try:
                length = int(self.headers.get("Content-Length") or -1)
                if not 0 <= length <= MAX_BODY:
                    return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            self._authorized(lambda: self._dispatch("post", urlsplit(self.path).path, body))

        def _authorized(self, action):
            if not guard.check_token(self.headers.get("Authorization")):
                return self._error(HTTPStatus.UNAUTHORIZED, "missing or invalid session token")
            try:
                action()
            except PipelineValidationError as error:
                self._error(HTTPStatus.UNPROCESSABLE_ENTITY, str(error), error.problems)
            except SecurityError as error:
                self._error(HTTPStatus.FORBIDDEN, str(error))
            except AtallaError as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error))
            except (KeyError, TypeError, ValueError) as error:
                self._error(HTTPStatus.BAD_REQUEST, f"bad request: {error}")
            except Exception as error:  # never leak a traceback to the browser
                print(f"runtime error: {type(error).__name__}: {error}", file=sys.stderr)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal error")

        def _dispatch(self, method, path, argument):
            name = path.removeprefix("/api/").replace("/", "_").replace("-", "_")
            handler = getattr(runtime, f"{method}_{name}", None) if name.isidentifier() else None
            if handler is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")
            self._json(HTTPStatus.OK, handler(argument))

        def _download(self, query):
            path = runtime.workspace.path(query["path"])
            top = path.relative_to(runtime.workspace.root).parts[:1]
            if top not in {("runs",), ("exports",)} or not path.is_file():
                raise SecurityError("only files under runs/ or exports/ can be downloaded")
            self._send(HTTPStatus.OK, path.read_bytes(), "application/octet-stream",
                       [("Content-Disposition", f'attachment; filename="{path.name}"')])

        def _static(self, path):
            if static is None:
                return self._error(HTTPStatus.NOT_FOUND, "no frontend build was provided")
            relative = path.lstrip("/") or "index.html"
            try:
                file = resolve_within(static, relative)
            except SecurityError:
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            # Static exports hold both "app.html" and an "app/" folder.
            sibling = file.with_name(file.name + ".html")
            if file.is_dir() and (file / "index.html").is_file():
                file = file / "index.html"
            elif not file.is_file() and file != static and sibling.is_file() and not sibling.is_symlink():
                file = sibling
            if not file.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "not found")
            kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self._send(HTTPStatus.OK, file.read_bytes(), kind)

    return Handler


def create_server(workspace_root, port: int = 8765, static: str | None = None,
                  allow_origins: tuple[str, ...] = ()):
    """Bind to loopback only. Returns ``(server, guard)``."""
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    guard = Guard(server.server_address[1], allow_origins)
    runtime = Runtime(Workspace(workspace_root))
    server.RequestHandlerClass = make_handler(
        runtime, guard, Path(static).resolve() if static else None)
    return server, guard


__all__ = ["create_server"]
