"""Controller for a paired molab GPU notebook, over the OFFICIAL ``marimo pair execute`` CLI and nothing else.

Topology: Studio (browser) -> authenticated loopback runtime (this process) -> ``marimo pair execute`` -> the notebook host.
What it is: a polled, authenticated bridge. Every call is one ``pair execute`` round trip (about 1.5 s measured), so chat output arrives in chunks
every couple of seconds and cancellation takes effect within a round trip or two. It is NOT a public port, a tunnel or an inference server.

What it will not do: take a URL, path, command or code from a caller. The only remote code is :mod:`molab_agent`, sent unchanged and addressed
with an allowlisted action and validated JSON parameters. The pair token is read from a 0600 file and handed to the CLI by file name, never on a
command line, in a log, in an error or to the browser. The notebook host never receives a Hugging Face or Firebase credential.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from ..engines import gpu_suite
from ..exceptions import EngineUnavailableError, SecurityError
from ..inference import models
from ..inference import structured
from ..inference.protocol import ChatDelta, ChatRequest, RuntimeHealth, ToolProposal

ALLOWED_HOST_SUFFIXES = (".molab.run", ".marimo.io")
AGENT_PATH = Path(__file__).with_name("molab_agent.py")
MARKER = "ATALLA_BRIDGE "
POLL_INTERVAL_S = 0.6          # pause between polls; one round trip adds about 1.5 s
STATUS_TTL_S = 10.0
CHAT_DEFAULTS = {"dtype": "float16", "max_model_len": 4096, "gpu_memory_utilization": 0.45}


class BridgeError(EngineUnavailableError):
    """The bridge could not complete a call. The message is scrubbed: no URL, token or path."""


def scrub(text: str) -> str:
    text = re.sub(r"https?://\S+", "<url>", text)
    return re.sub(r"[A-Za-z0-9_\-]{32,}", "<redacted>", text)[:300]


@dataclass(frozen=True)
class PairSession:
    url: str
    notebook: str
    token_file: str

    @classmethod
    def load(cls, directory: str | Path | None = None) -> "PairSession":
        base = Path(directory or os.environ.get("ATALLA_PAIR_DIR") or Path.home() / ".config" / "atalla" / "pair")
        info, token = base / "session.json", base / "marimo.token"
        for path, expected in ((base, 0o700), (token, 0o600), (info, None)):
            if not path.exists():
                raise BridgeError("no pairing found: run the official `marimo pair` setup first")
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode & 0o077 and path != info:
                raise BridgeError("the pairing folder or token file is readable by other users; chmod 700/600")
        data = json.loads(info.read_text())
        session = cls(url=str(data["url"]).rstrip("/"), notebook=str(data["notebook"]), token_file=str(token))
        session.check()
        return session

    def check(self) -> None:
        parts = urlsplit(self.url)
        host = parts.hostname or ""
        if parts.scheme != "https" or not host.endswith(ALLOWED_HOST_SUFFIXES) or parts.username or parts.password:
            raise SecurityError("the pairing URL must be an https address on molab.run or marimo.io")
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,80}", self.notebook):
            raise SecurityError("the pairing notebook id is malformed")


Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class PairTransport:
    """One allowlisted remote action per call."""

    def __init__(self, session: PairSession, marimo: str = "marimo", runner: Runner | None = None, timeout: float = 90.0,
                 reload: Callable[[], PairSession] | None = None):
        self.reload = reload   # re-read per call, so a new pairing takes effect without restarting the runtime
        self.session, self.marimo, self.runner, self.timeout = session, marimo, runner or subprocess.run, timeout
        self.source = AGENT_PATH.read_text()
        self.agent_sha256 = hashlib.sha256(self.source.encode()).hexdigest()
        self.last_round_trip_s: float | None = None
        self._slots = threading.Semaphore(2)

    def call(self, action: str, params: dict | None = None, timeout: float | None = None) -> dict:
        from . import molab_agent

        if action not in molab_agent.ACTIONS:
            raise BridgeError("unknown bridge action")
        body = json.dumps({**(params or {}), **({"agent_sha256": self.agent_sha256} if action == "hello" else {})}, separators=(",", ":"))
        if len(body) > 120_000:
            raise BridgeError("bridge request too large")
        script = f"{self.source}\n\nimport json as _json\nmain({action!r}, _json.loads({body!r}))\n"
        if self.reload:
            self.session = self.reload()
        command = [self.marimo]
        if self.marimo == "marimo" and not shutil.which("marimo") and find_spec("marimo"):
            command = [sys.executable, "-m", "marimo"]   # pip --user installs may leave the script off PATH
        with self._slots:
            with tempfile.TemporaryDirectory(prefix="atalla-bridge-") as tmp:
                os.chmod(tmp, 0o700)
                path = Path(tmp) / "call.py"
                path.write_text(script)
                started = time.monotonic()
                try:
                    done = self.runner([*command, "pair", "execute", "--url", self.session.url, "--token-file", self.session.token_file,
                                        "--notebook", self.session.notebook, "--file", str(path)],
                                       capture_output=True, text=True, timeout=timeout or self.timeout, shell=False)
                except subprocess.TimeoutExpired:
                    raise BridgeError("the paired notebook did not answer in time") from None
                except OSError:
                    raise BridgeError("the official `marimo` CLI could not be started") from None
                self.last_round_trip_s = round(time.monotonic() - started, 2)
        return self._parse(done)

    @staticmethod
    def _parse(done) -> dict:
        text = done.stdout or ""
        start = text.find("{")
        if done.returncode != 0 or start < 0:
            said = (done.stderr or "") + text
            if re.search(r"\b(410|404)\b|no longer|not found", said, re.I):
                raise BridgeError("the paired sandbox has ended: copy a new Pair command from molab and save the new URL, notebook id and token")
            if re.search(r"\b(401|403)\b|unauthorized|forbidden", said, re.I):
                raise BridgeError("the Pair token was refused: copy a new Pair command from molab and save the new token")
            raise BridgeError("the paired notebook refused or did not answer: " + scrub((done.stderr or "") + text))
        try:
            outer = json.loads(text[start:])
        except ValueError:
            raise BridgeError("unreadable answer from the pairing CLI") from None
        if not outer.get("success"):
            raise BridgeError("the paired notebook reported " + scrub(str(outer.get("outcome", "failure"))))
        for line in str(outer.get("stdout", "")).splitlines():
            if line.startswith(MARKER):
                answer = json.loads(line[len(MARKER):])
                if not answer.get("ok"):
                    raise BridgeError("the bridge agent refused: " + scrub(str(answer.get("refused") or answer.get("error") or "error")))
                return answer["result"]
        raise BridgeError("the bridge agent returned no result")


@dataclass
class BridgeConfig:
    """Where the SDK and the RAPIDS overlays live ON THE NOTEBOOK HOST. Fixed at start-up, never taken from a request."""

    sdk_src: str | None = None
    overlay: str | None = None
    extra_overlays: tuple[str, ...] = ()

    def agent_params(self) -> dict:
        return {"config": {"sdk_src": self.sdk_src, "overlay": self.overlay, "extra_overlays": list(self.extra_overlays)}}


class MolabBridge:
    def __init__(self, transport: PairTransport, config: BridgeConfig | None = None, clock: Callable[[], float] = time.monotonic):
        self.transport, self.config, self._clock = transport, config or BridgeConfig(), clock
        self._hello: tuple[float, dict] | None = None
        self._lock = threading.Lock()
        self.last_ok: float | None = None   # wall-clock of the last successful call

    def _call(self, action: str, params: dict | None = None, timeout: float | None = None) -> dict:
        result = self.transport.call(action, params, timeout)
        self.last_ok = time.time()
        return result

    # -- status ------------------------------------------------------------------------------------------------------------------------
    def status(self, force: bool = False) -> dict:
        with self._lock:
            cached = self._hello
            if not force and cached and self._clock() - cached[0] < STATUS_TTL_S:
                return {**cached[1], "cached": True}
        try:
            hello = self._call("hello", self.config.agent_params())
            chat = self._call("chat_status")
            answer = {"online": True, "protocol": hello["protocol"], "device": hello["gpu"], "versions": hello["versions"], "python": hello["python"],
                      "cpus_visible": hello["cpus_visible"], "chat": chat, "setup": hello.get("setup"), "agent_sha256": hello.get("agent_sha256"),
                      "transport": self._transport_info(), "last_heartbeat": self.last_ok, "error": None}
        except EngineUnavailableError as error:
            answer = {"online": False, "error": str(error)[:300], "last_heartbeat": self.last_ok, "transport": self._transport_info()}
        with self._lock:
            self._hello = (self._clock(), answer)
        return {**answer, "cached": False}

    def _transport_info(self) -> dict:
        return {"kind": getattr(self.transport, "kind", "marimo-pair"), "streaming": "polled", "round_trip_s": self.transport.last_round_trip_s}

    # -- GPU environment ---
    def provision(self, action: str = "status") -> dict:
        if action not in ("status", "start", "cancel"):
            raise SecurityError("provision action must be status, start or cancel")
        answer = self._call(f"provision_{action}", self.config.agent_params())
        if action != "status":
            with self._lock:
                self._hello = None
        return answer

    # -- analytics jobs ------------------------------------------------------------------------------------------------------------------
    def start_job(self, rows: int, seed: int) -> dict:
        if isinstance(rows, bool) or not isinstance(rows, int) or not 1_000 <= rows <= 200_000:
            raise SecurityError("rows must be an integer 1000..200000")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
            raise SecurityError("seed out of range")
        return self._call("job_start", {"kind": "analytics", "rows": rows, "seed": seed, **self.config.agent_params()})

    def job(self, job_id: str) -> dict:
        answer = self._call("job_status", {"job_id": job_id})
        if answer.get("state") == "done":
            report = gpu_suite.validate_report(answer.get("report"))   # strict: untrusted until validated here
            if report.run_id != job_id or report.source != "LIVE_GPU_JOB":
                raise BridgeError("the report does not belong to this job")
            answer["report"] = json.loads(report.model_dump_json(by_alias=True))
        else:
            answer.pop("report", None)
        return answer

    def cancel_job(self, job_id: str) -> dict:
        return self._call("job_cancel", {"job_id": job_id})


class PairChatEngine:
    """``Engine`` for the chat transport whose model runs in a vLLM worker on the notebook host (the real Atalla ``VllmEngine`` there)."""

    PROVENANCE = "UNVERIFIED"   # a remote worker cannot assert GPU validation for this runtime

    def __init__(self, bridge: MolabBridge, model_id: str, sleep: Callable[[float], None] = time.sleep, request_timeout_s: float = 300.0):
        if model_id not in models.allowed_models():
            raise EngineUnavailableError("model is not on the Atalla allowlist")
        self.bridge, self.model_id, self._sleep, self.request_timeout_s = bridge, model_id, sleep, request_timeout_s
        self._cancelled: set[str] = set()
        self._finished: dict[str, str] = {}
        self._proposals: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        self._remote: dict = {"state": "OFFLINE"}
        self._remote_at = 0.0
        self.error: str | None = None

    # -- loading -----------------------------------------------------------------------------------------------------------------------
    def load(self) -> dict:
        revision = models.pinned_revision(self.model_id)
        answer = self.bridge._call("chat_load", {"model_id": self.model_id, "revision": revision, **CHAT_DEFAULTS, **self.bridge.config.agent_params()})
        self._remote_at = 0.0
        return answer

    def unload(self) -> dict:
        return self.bridge._call("chat_unload")

    def _refresh(self, max_age: float = 4.0) -> dict:
        if time.monotonic() - self._remote_at > max_age:
            try:
                self._remote, self.error = self.bridge._call("chat_status"), None
            except EngineUnavailableError as error:
                self._remote, self.error = {"state": "OFFLINE"}, str(error)
            self._remote_at = time.monotonic()
        return self._remote

    # -- Engine protocol -------------------------------------------------------------------------------------------------------------------
    def health(self) -> RuntimeHealth:
        remote = self._refresh()
        state = remote.get("state", "OFFLINE")
        if state not in ("OFFLINE", "CONNECTING", "MODEL_LOADING", "READY", "GENERATING", "ERROR"):
            state = "ERROR"
        detail = self.error or remote.get("error") or ""
        if state == "READY" and remote.get("revision") and remote["revision"] != models.pinned_revision(self.model_id):
            state, detail = "ERROR", "the loaded revision differs from the pinned one"
        return RuntimeHealth(state=state, provenance=self.PROVENANCE, backend=f"vllm on molab GPU ({getattr(getattr(self.bridge, 'transport', None), 'kind', 'marimo pair')}, polled)",
                             detail=detail or f"{remote.get('model_id') or self.model_id} {str(remote.get('revision') or '')[:8]} {remote.get('dtype') or ''}".strip())

    def was_cancelled(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._cancelled

    def finish_reason(self, request_id: str) -> str | None:
        with self._lock:
            return self._finished.get(request_id)

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled.add(request_id)
        try:
            self.bridge._call("chat_cancel", {"request_id": request_id})
        except EngineUnavailableError:
            pass   # the polling loop also stops reading and reports the cancellation

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if request.model_id != self.model_id:
            raise EngineUnavailableError("this runtime serves a different model")
        remote = self._refresh(max_age=0.0)
        if remote.get("state") != "READY":
            raise EngineUnavailableError(f"the model is not ready (state {remote.get('state', 'OFFLINE')}); load it first")
        sent = self.bridge._call("chat_send", {"request": request.model_dump()})
        if not sent.get("accepted"):
            raise EngineUnavailableError(f"the worker did not accept the request ({sent.get('reason', 'refused')})")
        cursor, index, deadline = 0, 0, time.monotonic() + self.request_timeout_s
        while True:
            if self.was_cancelled(request.request_id):
                # one more poll collects whatever was produced before the worker saw the flag, then ends
                self._drain(request.request_id, cursor)
                with self._lock:
                    self._finished[request.request_id] = "cancelled"
                return
            if time.monotonic() > deadline:
                self.cancel(request.request_id)
                raise EngineUnavailableError("generation exceeded the request timeout")
            polled = self.bridge._call("chat_poll", {"request_id": request.request_id, "cursor": cursor})
            cursor = polled["cursor"]
            for event in polled["events"]:
                if "proposals" in event:
                    with self._lock:
                        self._proposals[request.request_id] = [p for p in event["proposals"] if isinstance(p, dict)][:1]
                    continue
                if event.get("done"):
                    if event.get("finish") == "error":
                        raise EngineUnavailableError("the model worker reported an error: " + scrub(str(event.get("error", ""))))
                    with self._lock:
                        self._finished[request.request_id] = event.get("finish", "stop")
                        if event.get("finish") == "cancelled":
                            self._cancelled.add(request.request_id)
                    return
                yield ChatDelta(request_id=request.request_id, index=index, text=str(event.get("t", "")), provenance=self.PROVENANCE)
                index += 1
            if not polled["done"] and not polled["worker_alive"]:
                raise EngineUnavailableError("the model worker on the notebook host stopped")
            self._sleep(POLL_INTERVAL_S)

    def propose(self, request: ChatRequest) -> list[ToolProposal]:
        """The remote model's guided-JSON proposal, re-validated HERE against the registered tools and the opted-in dataset ids (remote output
        is untrusted). Never executed; Studio shows it for an explicit decision."""
        with self._lock:
            raw = self._proposals.pop(request.request_id, [])
        found: list[ToolProposal] = []
        for item in raw:
            found.extend(structured.parse_proposal(json.dumps({"tool": item.get("tool"), "arguments": item.get("arguments")}), request.dataset_ids))
        return found

    def _drain(self, request_id: str, cursor: int) -> None:
        try:
            self.bridge._call("chat_poll", {"request_id": request_id, "cursor": cursor})
        except EngineUnavailableError:
            pass

    def close(self) -> None:
        try:
            self.unload()
        except EngineUnavailableError:
            pass


def new_request_id() -> str:
    return "req-" + uuid.uuid4().hex[:16]


__all__ = ["BridgeConfig", "BridgeError", "MolabBridge", "PairChatEngine", "PairSession", "PairTransport"]
