"""FastAPI/ASGI adapter for the Atalla runtime.

It serves the SAME ``Runtime`` object as the stdlib server: the route lookup (``handler_for``), the error mapping (``http_error``), the
guard (token, Host, Origin, rate limit), the body limit and the response headers are shared or identical, so there is one execution
authority. It binds 127.0.0.1 only, runs one worker (no reload, no process pool: CUDA state lives in the existing session process), and
exposes a ``ThreadingHTTPServer``-shaped handle (``server_address``, ``serve_forever``, ``shutdown``, ``server_close``) so ``cloud_worker`` and
the CLI can use either backend unchanged.

Needs the optional ``runtime-api`` extra (fastapi, uvicorn). Importing :mod:`atalla` never imports this module.
"""

import asyncio
import mimetypes
import re
import secrets
import socket
import threading
from http import HTTPStatus
from pathlib import Path

from ..exceptions import SecurityError
from ..security.paths import resolve_within
from .api import MAX_BODY, ChatHttpError, Runtime, handler_for, http_error
from .permissions import Guard
from .workspace import Workspace

REQUEST_ID = re.compile(r"^[A-Za-z0-9_.-]{8,64}$")
RETRYABLE = {429, 502, 503, 504}
CODES = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 409: "conflict", 413: "too_large", 415: "unsupported_media_type",
         422: "invalid", 429: "rate_limited", 500: "internal", 503: "unavailable"}
SECURITY_HEADERS = {"x-content-type-options": "nosniff", "x-frame-options": "DENY", "referrer-policy": "no-referrer", "cache-control": "no-store"}


def _problem(status: int, message: str, request_id: str, problems=None) -> dict:
    """The legacy ``{error, problems}`` body plus additive typed fields."""
    return {"error": message, "problems": problems or [message], "code": CODES.get(int(status), "error"), "request_id": request_id, "retryable": int(status) in RETRYABLE}


def create_app(runtime: Runtime, guard: Guard, static: Path | None = None):
    import anyio
    import anyio.to_thread
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from starlette.concurrency import run_in_threadpool

    app = FastAPI(title="Atalla runtime", docs_url=None, redoc_url=None, openapi_url=None)   # no interactive docs on a token-bearing runtime

    def request_id_of(request: Request) -> str:
        given = request.headers.get("x-request-id", "")
        return given if REQUEST_ID.match(given) else secrets.token_hex(8)

    def cors(request: Request) -> dict[str, str]:
        origin = request.headers.get("origin")
        if not origin or origin not in guard.origins:
            return {}
        headers = {"access-control-allow-origin": origin, "access-control-allow-headers": "Authorization, Content-Type, X-Request-Id",
                   "access-control-allow-methods": "GET, POST", "access-control-max-age": "60", "vary": "Origin"}
        if request.headers.get("access-control-request-private-network") == "true":
            headers["access-control-allow-private-network"] = "true"
        return headers

    def fail(request: Request, status: int, message: str, problems=None) -> JSONResponse:
        headers = {**SECURITY_HEADERS, **cors(request)}
        return JSONResponse(_problem(status, message, request.state.request_id, problems), status_code=int(status), headers=headers)

    def ok(request: Request, value) -> Response:
        import json

        return Response(json.dumps(value, default=str).encode(), media_type="application/json", headers={**SECURITY_HEADERS, **cors(request)})

    class Gate:
        """Pure ASGI middleware (BaseHTTPMiddleware would hide client disconnects from streaming responses)."""

        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.inner(scope, receive, send)
            request = Request(scope, receive)
            scope.setdefault("state", {})["request_id"] = request_id_of(request)
            refusal = None
            if not guard.check_host(request.headers.get("host")):
                refusal = fail(request, HTTPStatus.FORBIDDEN, "unrecognized Host header")
            elif not guard.check_origin(request.headers.get("origin")):
                refusal = fail(request, HTTPStatus.FORBIDDEN, "origin not allowed")
            elif not guard.allow():
                refusal = fail(request, HTTPStatus.TOO_MANY_REQUESTS, "rate limit")
            elif request.method == "OPTIONS":
                refusal = Response(status_code=204, headers={**SECURITY_HEADERS, **cors(request)})
            if refusal is not None:
                refusal.headers["x-request-id"] = scope["state"]["request_id"]
                return await refusal(scope, receive, send)

            async def tagged(message):
                if message["type"] == "http.response.start" and not any(k == b"x-request-id" for k, _ in message["headers"]):
                    message["headers"] = [*message["headers"], (b"x-request-id", scope["state"]["request_id"].encode())]
                await send(message)

            await self.inner(scope, receive, tagged)

    app.add_middleware(Gate)

    def authorized(request: Request) -> bool:
        return guard.check_token(request.headers.get("authorization"))

    async def read_json(request: Request):
        """Bounded even without Content-Length (chunked bodies are counted as they arrive)."""
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return fail(request, HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY):
            return fail(request, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
        size, chunks = 0, []
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY:
                return fail(request, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
            chunks.append(chunk)
        import json

        try:
            body = json.loads(b"".join(chunks))
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return fail(request, HTTPStatus.BAD_REQUEST, "invalid JSON body")
        return body

    async def invoke(request: Request, handler, argument):
        try:
            return ok(request, await run_in_threadpool(handler, argument))   # blocking GPU RPC and file IO never run on the event loop
        except Exception as error:
            status, message, problems = http_error(error)
            return fail(request, status, message, problems)

    def cancel_engine(request_id: str) -> None:
        try:
            runtime._chat().cancel({"request_id": request_id})
        except Exception:
            pass

    def close_when_idle(frames) -> None:
        """A generator cannot be closed while another thread is inside it. Closing it (which frees the chat slot) waits, in this
        background thread, until the in-flight token step returns; nothing else waits for it."""
        for _ in range(30_000):   # up to ~10 minutes; the engine was already told to stop
            try:
                frames.close()
                return
            except ValueError:
                threading.Event().wait(0.02)

    async def chat_stream(request: Request, body: dict):
        from ..inference.transport import ChatError

        service = runtime._chat()
        try:
            chat_request = await run_in_threadpool(service.validate, body)      # reads dataset metadata and the schema: blocking, never on the loop
            await run_in_threadpool(service.acquire, chat_request.request_id)
        except ChatError as error:
            return fail(request, error.status, str(error))
        frames = service.stream(chat_request)

        async def body_iterator():
            try:
                while True:
                    chunk = await anyio.to_thread.run_sync(next, frames, None, abandon_on_cancel=True)   # a disconnect must not wait for a blocked step
                    if chunk is None:
                        break
                    yield chunk
            finally:   # a disconnect cancels this task: ask the engine to stop now, close the generator (freeing the slot) when its step exits
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(cancel_engine, chat_request.request_id)
                threading.Thread(target=close_when_idle, args=(frames,), daemon=True, name="chat-close").start()

        try:
            headers = {**SECURITY_HEADERS, **cors(request), "x-accel-buffering": "no", "x-request-id": request.state.request_id}
            return StreamingResponse(body_iterator(), media_type="text/event-stream; charset=utf-8", headers=headers)
        except BaseException:
            frames.close()       # a start that failed before the first frame frees only its own slot
            raise

    def download(request: Request) -> Response:
        path = runtime.workspace.path(request.query_params["path"])
        top = path.relative_to(runtime.workspace.root).parts[:1]
        if top not in {("runs",), ("exports",)} or not path.is_file():
            raise SecurityError("only files under runs/ or exports/ can be downloaded")
        return Response(path.read_bytes(), media_type="application/octet-stream", headers={**SECURITY_HEADERS, **cors(request), "content-disposition": f'attachment; filename="{path.name}"'})

    @app.get("/api/{route:path}", include_in_schema=False)
    async def api_get(route: str, request: Request):
        if not authorized(request):
            return fail(request, HTTPStatus.UNAUTHORIZED, "missing or invalid session token")
        path = f"/api/{route}"
        if path == "/api/download":
            try:
                return await run_in_threadpool(download, request)
            except Exception as error:
                status, message, problems = http_error(error)
                return fail(request, status, message, problems)
        handler = handler_for(runtime, "get", path)
        if handler is None:
            return fail(request, HTTPStatus.NOT_FOUND, "no such endpoint")
        return await invoke(request, handler, {k: v for k, v in request.query_params.items()})

    @app.post("/api/{route:path}", include_in_schema=False)
    async def api_post(route: str, request: Request):
        if not authorized(request):
            return fail(request, HTTPStatus.UNAUTHORIZED, "missing or invalid session token")
        body = await read_json(request)
        if isinstance(body, Response):
            return body
        path = f"/api/{route}"
        if path == "/api/chat/stream":
            return await chat_stream(request, body)
        handler = handler_for(runtime, "post", path)
        if handler is None:
            return fail(request, HTTPStatus.NOT_FOUND, "no such endpoint")
        return await invoke(request, handler, body)

    @app.get("/{path:path}", include_in_schema=False)
    async def frontend(path: str, request: Request):
        if static is None:
            return fail(request, HTTPStatus.NOT_FOUND, "no frontend build was provided")
        relative = path.lstrip("/") or "index.html"
        try:
            file = resolve_within(static, relative)
        except SecurityError:
            return fail(request, HTTPStatus.NOT_FOUND, "not found")
        sibling = file.with_name(file.name + ".html")
        if file.is_dir() and (file / "index.html").is_file():
            file = file / "index.html"
        elif not file.is_file() and file != static and sibling.is_file() and not sibling.is_symlink():
            file = sibling
        if not file.is_file():
            return fail(request, HTTPStatus.NOT_FOUND, "not found")
        return Response(file.read_bytes(), media_type=mimetypes.guess_type(file.name)[0] or "application/octet-stream", headers={**SECURITY_HEADERS})

    return app


class AsgiServer:
    """What ``cloud_worker`` and the CLI need from a server: the bound address, a blocking ``serve_forever``, ``shutdown`` and ``server_close``."""

    def __init__(self, app, sock: socket.socket):
        import uvicorn

        self.socket, self.server_address = sock, sock.getsockname()[:2]
        config = uvicorn.Config(app, log_level="warning", access_log=False, server_header=False, date_header=False, http="h11", lifespan="off",
                                timeout_keep_alive=5, limit_concurrency=64, workers=1, reload=False)
        self._server = uvicorn.Server(config)
        self._done = threading.Event()

    def serve_forever(self) -> None:
        try:
            asyncio.run(self._server.serve(sockets=[self.socket]))
        finally:
            self._done.set()

    def wait_ready(self, timeout: float = 10.0) -> bool:
        end = threading.Event()
        for _ in range(int(timeout / 0.02)):
            if self._server.started:
                return True
            end.wait(0.02)
        return False

    def shutdown(self) -> None:
        self._server.should_exit = True
        self._done.wait(10)

    def server_close(self) -> None:
        try:
            self.socket.close()
        except OSError:
            pass


def create_asgi_server(workspace_root, port, static, allow_origins, chat_engine, bridge, session):
    """Same contract as ``create_server``: ``(server, guard)``. Binds 127.0.0.1 (port 0 allowed) BEFORE building the guard so Host checks know the port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(64)
    sock.setblocking(False)
    guard = Guard(sock.getsockname()[1], allow_origins)
    chat = None
    if chat_engine is not None:
        from ..inference.transport import ChatService

        chat = ChatService(chat_engine, "default")
    runtime = Runtime(Workspace(workspace_root), chat, bridge, chat_engine, session)
    runtime.guard = guard
    if chat is not None:
        chat.context_provider = runtime.dataset_context
    app = create_app(runtime, guard, Path(static).resolve() if static else None)
    server = AsgiServer(app, sock)
    server.runtime = runtime
    return server, guard


__all__ = ["create_app", "create_asgi_server", "AsgiServer"]
