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


def login(code: str | None = None, *, relogin: bool = False) -> dict:
    """Start (or keep) the Studio relay worker on this host. Returns the sanitized worker state."""
    from .runtime import cloud_worker

    if not relogin and cloud_worker.status().get("state") in LIVE:
        return cloud_worker.status()          # like wandb: an existing session is reused
    value = _code(code)
    cloud_worker.parse_code(value)            # a bad code fails here, before anything is started
    state = cloud_worker.start(value)
    return {k: v for k, v in state.items() if k not in ("code", "key", "token")}


def status() -> dict:
    from .runtime import cloud_worker

    return cloud_worker.status()


def logout() -> dict:
    from .runtime import cloud_worker

    return cloud_worker.stop()
