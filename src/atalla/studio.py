"""Connect a molab notebook to Atalla Studio, the way ``wandb.login()`` connects a notebook to W&B, but with no long-lived secret.

    import atalla
    atalla.login()                 # reads ATALLA_CONNECT_CODE, or asks for the code in a terminal
    atalla.login(code)             # in marimo/molab pass the value of a password input: mo.ui.text(kind="password")
    atalla.status()                # {"state": "CONNECTED", ...}
    atalla.logout()

What differs from W&B on purpose:
  * the Connect code belongs to ONE Studio session (it expires with it), so it is never written to disk, ``~/.netrc`` or the environment;
  * nothing is uploaded. Studio pulls bounded, typed results through the encrypted relay when you ask for them;
  * messages and return values never contain the code.
"""

from __future__ import annotations

import getpass
import os
import sys

ENV = "ATALLA_CONNECT_CODE"
LIVE = ("STARTING", "CONNECTED", "RECONNECTING")


def _code(code: str | None) -> str:
    from .runtime.cloud_worker import CloudError

    found = (code or os.environ.get(ENV) or "").strip()
    if not found and sys.stdin is not None and sys.stdin.isatty():
        found = getpass.getpass("Atalla Studio connect code (hidden): ").strip()
    if not found:
        raise CloudError(
            f"no connect code. Copy one from Studio (Settings -> Runtime), then pass atalla.login(code) "
            f"or set {ENV}. In marimo use mo.ui.text(kind='password') and pass its value."
        )
    return found


def _fingerprint(code: str) -> str:
    import hashlib

    from .runtime.cloud_worker import parse_code

    return hashlib.sha256(parse_code(code).sid.encode()).hexdigest()[:16]


def _fp_path() -> str:
    from .runtime import cloud_worker

    return os.path.join(cloud_worker.ROOT, "login.fp")


def login(code: str | None = None, *, relogin: bool = False, authorize: bool = False, backend: str | None = None) -> dict:
    """Start (or keep) the Studio relay worker on this host. Returns the sanitized worker state.

    A running worker is reused only when no code is given or the given code is for the same Studio session.
    A different code is never ignored: pass ``relogin=True`` to replace the running worker.
    ``backend`` is "legacy" (the standard-library server, the default) or "asgi" (needs the runtime-api extra); it is never changed silently, and a
    backend that cannot start here is reported by name before a running worker is touched.
    ``authorize=True`` asks Studio for approval through a link instead of a pasted code (see ``atalla.pairing``).
    """
    from .runtime import cloud_worker

    live = cloud_worker.status().get("state") in LIVE
    explicit = bool((code or "").strip())
    if live and not relogin:
        if not explicit:
            return cloud_worker.status()          # like wandb: an existing session is reused
        try:
            with open(_fp_path()) as handle:
                same = handle.read().strip() == _fingerprint(code)
        except OSError:
            same = False
        if same:
            return cloud_worker.status()
        raise cloud_worker.CloudError("a Studio worker is already running and this code is not known to belong to it; "
                                      "call atalla.login(code, relogin=True) to replace it, or atalla.logout() first")
    if authorize and not (code or "").strip():
        from . import pairing

        pending = pairing.begin()
        print(f"Open this link while signed in to Atalla Studio, then press Approve:\n  {pending.url}", flush=True)
        code = pending.wait()
    value = _code(code)
    fingerprint = _fingerprint(value)             # a bad code fails here, before anything is started
    state = cloud_worker.start(value, backend=backend) if backend else cloud_worker.start(value)
    if state.get("state") == "FAILED":
        return {k: v for k, v in state.items() if k not in ("code", "key", "token")}   # nothing was replaced; do not record a fingerprint
    try:
        os.makedirs(cloud_worker.ROOT, exist_ok=True)
        with open(_fp_path(), "w") as handle:
            handle.write(fingerprint)
    except OSError:
        pass
    return {k: v for k, v in state.items() if k not in ("code", "key", "token")}


def status() -> dict:
    from .runtime import cloud_worker

    return cloud_worker.status()


def logout() -> dict:
    from .runtime import cloud_worker

    return cloud_worker.stop()
