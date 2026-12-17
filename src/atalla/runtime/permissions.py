"""Request authentication: session token, Host and Origin checks, rate limit."""

import hmac
import secrets
import threading
import time


class Guard:
    def __init__(self, port: int, extra_origins: tuple[str, ...] = (), rate: float = 20.0,
                 burst: int = 80):
        self.token = secrets.token_urlsafe(32)
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://{h}" for h in self.hosts} | set(extra_origins)
        self.rate, self.burst = rate, burst
        self._allowance, self._last = float(burst), time.monotonic()
        self._lock = threading.Lock()

    def rotate(self) -> None:
        """Invalidate the session token (sign-out). Callers learn the new one only from the operator's terminal."""
        with self._lock:
            self.token = secrets.token_urlsafe(32)
            if self.on_rotate:
                self.on_rotate(self.token)

    on_rotate = None

    def check_host(self, host: str | None) -> bool:
        """Rejects DNS-rebinding requests that arrive under another name."""
        return host in self.hosts

    def check_origin(self, origin: str | None) -> bool:
        return origin is None or origin in self.origins

    def check_token(self, header: str | None) -> bool:
        scheme, _, value = (header or "").partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(value.encode(), self.token.encode())

    def allow(self) -> bool:
        with self._lock:
            current = time.monotonic()
            self._allowance = min(self.burst, self._allowance + (current - self._last) * self.rate)
            self._last = current
            if self._allowance < 1:
                return False
            self._allowance -= 1
            return True
