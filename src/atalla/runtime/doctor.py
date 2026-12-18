"""``atalla runtime doctor``: one line per link of Studio -> runtime -> molab GPU. No token, URL or notebook id is printed."""

import json
import urllib.error
import urllib.request

from .. import __version__
from ..exceptions import AtallaError
from .molab_bridge import MolabBridge, PairSession, PairTransport


def _listener(port: int) -> dict:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5)
    except urllib.error.HTTPError as error:
        if error.code == 401:
            return {"ok": True, "detail": f"a runtime is listening on port {port} and requires its session token"}
        return {"ok": False, "detail": f"port {port} answered HTTP {error.code}; is another program using it?"}
    except OSError:
        return {"ok": False, "detail": f"nothing is listening on port {port}: start `atalla runtime serve`"}
    return {"ok": False, "detail": f"port {port} answered without asking for a token; this is not an Atalla runtime"}


def diagnose(port: int = 8765, pair_dir=None, bridge=None) -> list[dict]:
    found = [{"check": "SDK", "ok": True, "detail": __version__}, {"check": "runtime", **_listener(port)}]
    try:
        bridge = bridge or MolabBridge(PairTransport(PairSession.load(pair_dir)))
    except (AtallaError, OSError, ValueError, KeyError) as error:
        return [*found, {"check": "pairing", "ok": False, "detail": str(error)[:200]}]
    status = bridge.status(force=True)
    if not status["online"]:
        return [*found, {"check": "molab GPU", "ok": False, "detail": status["error"]}]
    device = status.get("device") or {}
    found.append({"check": "molab GPU", "ok": bool(device), "detail": f"{device.get('name', 'no GPU visible')}, compute capability {device.get('compute_capability', '?')}"})
    found.append({"check": "SDK on molab", "ok": bool(status["versions"].get("atalla-ai")),
                  "detail": status["versions"].get("atalla-ai") or "not installed: pip install the released wheel in the notebook"})
    setup = status.get("setup") or {"state": "UNKNOWN"}
    found.append({"check": "RAPIDS environment", "ok": setup["state"] == "READY",
                  "detail": json.dumps(setup["state"]) if setup["state"] == "READY" else f"{setup['state']}: {setup.get('detail') or 'press Prepare GPU environment in Studio or notebook 25'}"})
    return found
