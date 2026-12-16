"""Remote serving-host provider: DISABLED by default and ``NOT_CONFIGURED`` until a deployer sets every field on purpose.

It speaks to a separately provisioned and authorized serving host. It is never a route to a notebook session: molab is not an inference service, and
nothing here accepts a URL from a model, a browser or a request. Safeguards: an explicit https endpoint and exact host allowlist, the resolved address
must be public (loopback only with ``allow_loopback``, for tests), the connection goes to the vetted address (no re-resolution), redirects are not
followed, bounded request/response sizes, timeouts, a per-minute rate limit, and the credential is read from an environment variable by name at call
time (never stored, logged or put in an error). Results are always ``UNVERIFIED``: a remote host cannot assert GPU validation for this runtime.
"""

import http.client
import ipaddress
import json
import os
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..exceptions import EngineUnavailableError, SecurityError
from .protocol import ChatDelta, ChatRequest, RuntimeHealth

PROVIDER_ID = "remote-serving-host"
PATH = "/v1/atalla/chat"  # fixed; the path is never taken from configuration, a request or a model


class RemoteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    endpoint: str | None = None                       # https://host[:port]  (no path, query or credentials)
    allowed_hosts: tuple[str, ...] = ()               # exact host names; the endpoint host must be one of them
    allowed_model_ids: tuple[str, ...] = ()
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]{2,63}$")  # NAME of an environment variable, never the secret
    timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    max_request_bytes: int = Field(default=256_000, ge=1_024, le=2_000_000)
    max_response_bytes: int = Field(default=512_000, ge=1_024, le=4_000_000)
    requests_per_minute: int = Field(default=30, ge=1, le=600)
    allow_loopback: bool = False                      # tests only: permits 127.0.0.1/::1 over plain http

    @model_validator(mode="after")
    def _complete(self):
        if not self.enabled:
            return self
        if not self.endpoint or not self.allowed_hosts or not self.allowed_model_ids:
            raise ValueError("enabled needs endpoint, allowed_hosts and allowed_model_ids")
        parts = urlsplit(self.endpoint)
        if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ValueError("endpoint must be scheme://host[:port] without credentials, path, query or fragment")
        if parts.scheme == "http" and not self.allow_loopback:
            raise ValueError("cleartext http is only permitted with allow_loopback (tests)")
        if parts.hostname not in self.allowed_hosts:
            raise ValueError("the endpoint host is not in allowed_hosts")
        return self


def vet_address(address: str, *, allow_loopback: bool) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        if allow_loopback:
            return ip
        raise SecurityError("loopback addresses are not allowed")
    if not ip.is_global or ip.is_multicast:
        raise SecurityError("the host resolves to a non-public address")  # private, link-local (incl. metadata), reserved, unspecified
    return ip


class RemoteProvider:
    """Implements the Engine protocol. Disabled configs never touch the network."""

    def __init__(self, config: RemoteConfig | None = None):
        self.config = config or RemoteConfig()
        self._lock = threading.Lock()
        self._stamps: list[float] = []
        self._cancelled: set[str] = set()
        self._connections: dict[str, http.client.HTTPConnection] = {}
        self.closed = False

    # -- status ---------------------------------------------------------------------------------------------------------------------
    def status(self) -> dict:
        if not self.config.enabled:
            return {"id": PROVIDER_ID, "state": "NOT_CONFIGURED", "detail": "disabled by default; needs a separately provisioned and authorized serving host"}
        return {"id": PROVIDER_ID, "state": "CONFIGURED", "provenance": "UNVERIFIED", "detail": "configured; reachability is not checked until a request is made"}

    def health(self) -> RuntimeHealth:
        if not self.config.enabled or self.closed:
            return RuntimeHealth(state="OFFLINE", provenance="UNVERIFIED", backend=None, detail="NOT_CONFIGURED")
        return RuntimeHealth(state="READY", provenance="UNVERIFIED", backend="remote", detail="remote serving host configured (not verified)")

    # -- request path ---------------------------------------------------------------------------------------------------------------
    def _rate_limit(self):
        now = time.monotonic()
        with self._lock:
            self._stamps = [t for t in self._stamps if now - t < 60]
            if len(self._stamps) >= self.config.requests_per_minute:
                raise EngineUnavailableError("remote provider rate limit reached")
            self._stamps.append(now)

    def _connect(self) -> http.client.HTTPConnection:
        parts = urlsplit(self.config.endpoint)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        host = parts.hostname
        last = None
        for family, kind, proto, _canon, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            try:
                address = vet_address(sockaddr[0], allow_loopback=self.config.allow_loopback)
                if parts.scheme == "http" and not address.is_loopback:
                    raise SecurityError("cleartext http is only permitted to a loopback address")
            except SecurityError as error:
                last = error
                continue
            raw = socket.socket(family, kind, proto)
            raw.settimeout(self.config.timeout_seconds)
            try:
                raw.connect(sockaddr)  # the vetted address; the name is not resolved again
            except OSError as error:
                raw.close()
                last = error
                continue
            if parts.scheme == "https":
                raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
            connection = http.client.HTTPConnection(host, port, timeout=self.config.timeout_seconds)
            connection.sock = raw
            return connection
        if isinstance(last, SecurityError):
            raise last
        raise EngineUnavailableError("cannot reach the remote serving host")

    def stream(self, request: ChatRequest) -> Iterator[ChatDelta]:
        if self.closed:
            raise EngineUnavailableError("engine is closed")
        if not self.config.enabled:
            raise EngineUnavailableError("NOT_CONFIGURED: the remote provider is disabled")
        if request.model_id not in self.config.allowed_model_ids:
            raise SecurityError("this model is not served by the configured remote host")
        body = json.dumps({"request_id": request.request_id, "model_id": request.model_id, "max_tokens": request.max_tokens,
                           "temperature": request.temperature, "messages": [m.model_dump(exclude={"schema_version"}) for m in request.messages]}).encode()
        if len(body) > self.config.max_request_bytes:
            raise SecurityError("the request is larger than the configured limit")
        self._rate_limit()
        headers = {"Content-Type": "application/json", "Accept": "application/x-ndjson", "Content-Length": str(len(body))}
        if self.config.api_key_env:
            secret = os.environ.get(self.config.api_key_env)
            if not secret:
                raise EngineUnavailableError("AUTH_REQUIRED: the credential environment variable is not set")
            headers["Authorization"] = "Bearer " + secret
        connection = self._connect()
        with self._lock:
            self._connections[request.request_id] = connection
        try:
            try:
                connection.request("POST", PATH, body=body, headers=headers)
                response = connection.getresponse()
            except (OSError, http.client.HTTPException):
                raise EngineUnavailableError("the remote serving host did not answer") from None
            except ValueError:   # http.client puts the whole header, credential included, in this message
                raise EngineUnavailableError("AUTH_REQUIRED: the credential cannot be sent as an HTTP header") from None
            if 300 <= response.status < 400:
                raise SecurityError("the remote host answered with a redirect; redirects are not followed")
            if response.status in (401, 403):
                raise EngineUnavailableError("AUTH_REQUIRED: the remote host refused the credential")
            if response.status != 200:
                raise EngineUnavailableError(f"the remote host answered {response.status}")
            if response.getheader("Content-Type", "").split(";")[0].strip() != "application/x-ndjson":
                raise EngineUnavailableError("unexpected content type from the remote host")
            received, index = 0, 0
            while index < request.max_tokens:
                with self._lock:
                    if request.request_id in self._cancelled:
                        break
                try:
                    line = response.readline(self.config.max_response_bytes + 1)
                except (OSError, http.client.HTTPException):
                    if request.request_id in self._cancelled:
                        break
                    raise EngineUnavailableError("the remote stream was interrupted") from None
                if not line:
                    break
                received += len(line)
                if received > self.config.max_response_bytes:
                    raise SecurityError("the remote response exceeded the configured limit")
                try:
                    item = json.loads(line)
                    text = item["text"]
                except (ValueError, KeyError, TypeError):
                    raise EngineUnavailableError("the remote host sent a malformed record") from None
                if not isinstance(text, str):
                    raise EngineUnavailableError("the remote host sent a malformed record")
                yield ChatDelta(request_id=request.request_id, index=index, text=text, provenance="UNVERIFIED")
                index += 1
        finally:
            with self._lock:
                self._connections.pop(request.request_id, None)
            connection.close()

    def was_cancelled(self, request_id: str) -> bool:
        return request_id in self._cancelled

    def cancel(self, request_id: str) -> None:
        with self._lock:
            self._cancelled.add(request_id)
            connection = self._connections.get(request_id)
        if connection is not None and connection.sock is not None:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self) -> None:
        self.closed = True
        for request_id in list(self._connections):
            self.cancel(request_id)
