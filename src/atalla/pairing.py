"""Authorize this notebook from Studio with one click, the way ``wandb login`` opens an authorize page: no copying a code.

    pairing = atalla.pairing.begin()      # prints/returns a link
    code = pairing.wait()                 # blocks (bounded) in the cell you ran, until you press Approve in Studio

How it stays safe without a server:
  * the link carries a random secret in its ``#fragment`` (browsers never send fragments to servers);
  * the database only ever holds a request and an AES-GCM grant keyed from that secret, so it cannot read the Connect code;
  * a request lives at most ten minutes and the rules let only a signed-in (non-anonymous) account approve it, once.
Approve only a link that YOUR notebook just printed: whoever approves it receives your Studio session.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import secrets
import time
from urllib.parse import quote, urlsplit

from .runtime.cloud_worker import CODE_PREFIX, CloudError, Identity, _database, parse_code

SCHEMA = "atalla.pair/1"
STUDIO = "https://atalla-ai-studio.web.app"
REQUEST_SECONDS = 540          # the rules cap a request at 600 s
POLL_SECONDS = 2.0


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def pairing_id(secret: bytes) -> str:
    return _b64(hashlib.sha256(secret).digest())


def _aead(secret: bytes, pid: str):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=SCHEMA.encode(), info=pid.encode()).derive(secret)
    return AESGCM(key), f"{SCHEMA}|{pid}".encode()


def seal_grant(secret: bytes, code: str, iv: bytes | None = None) -> dict:
    """What Studio writes. Present here so the format has one tested definition on each side."""
    pid = pairing_id(secret)
    aead, aad = _aead(secret, pid)
    iv = iv or os.urandom(12)
    return {"iv": _b64(iv), "ct": _b64(aead.encrypt(iv, code.encode(), aad))}


def open_grant(secret: bytes, grant: dict) -> str:
    pid = pairing_id(secret)
    aead, aad = _aead(secret, pid)
    try:
        code = aead.decrypt(_unb64(grant["iv"]), _unb64(grant["ct"]), aad).decode()
    except Exception:
        raise CloudError("the approval could not be opened; start a new authorization") from None
    parse_code(code)       # refuse anything that is not a well-formed Connect code
    return code


class Database:
    """The three REST calls pairing needs. Uses the notebook's own anonymous Firebase account; nothing is stored on disk."""

    def __init__(self, config: dict, identity: Identity | None = None):
        self.base = _database(str(config["database"]))
        self.identity = identity or Identity(str(config["apiKey"]))
        self._namespace = "" if urlsplit(self.base).scheme == "https" else "?ns=" + os.environ.get("ATALLA_RELAY_NAMESPACE", "demo-atalla")

    def call(self, method: str, path: str, value=None):
        parts = urlsplit(self.base)
        kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        query = f"{self._namespace}{'&' if self._namespace else '?'}auth={quote(self.identity.token())}"
        body = None if value is None else json.dumps(value, separators=(",", ":"))
        connection = kind(parts.hostname, parts.port, timeout=30)
        try:
            connection.request(method, f"/{path}.json{query}", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException):
            raise CloudError("Studio's database did not answer") from None
        finally:
            connection.close()
        if response.status in (401, 403):
            raise CloudError("Studio refused the request (the project may not allow anonymous sign-in, or the pairing rules are not deployed)")
        if response.status != 200:
            raise CloudError(f"Studio's database answered HTTP {response.status}")
        return json.loads(data or b"null")


def fetch_config(studio: str = STUDIO) -> dict:
    """Studio publishes its public web config (project API key and database address) next to the app."""
    parts = urlsplit(studio)
    if parts.scheme != "https" or not parts.hostname or not parts.hostname.endswith((".web.app", ".firebaseapp.com")):
        raise CloudError("studio must be an https Firebase Hosting address")
    connection = http.client.HTTPSConnection(parts.hostname, timeout=20)
    try:
        connection.request("GET", "/atalla-config.json")
        response = connection.getresponse()
        data = json.loads(response.read(20_000) or b"{}")
    except (OSError, ValueError, http.client.HTTPException):
        raise CloudError("could not read Studio's public configuration") from None
    finally:
        connection.close()
    if response.status != 200 or not isinstance(data, dict) or "apiKey" not in data or "database" not in data:
        raise CloudError("Studio does not publish a pairing configuration yet; paste a Connect code instead")
    return data


class Pairing:
    def __init__(self, db, secret: bytes, studio: str, expires_at: float, clock=time.time, sleep=time.sleep):
        self._db, self._secret, self.expires_at, self._clock, self._sleep = db, secret, expires_at, clock, sleep
        self.pid = pairing_id(secret)
        self.url = f"{studio.rstrip('/')}/app/authorize#{_b64(secret)}"

    def __repr__(self) -> str:   # the link is the secret
        return "Pairing(<link hidden>)"

    def wait(self, timeout: float = 300.0) -> str:
        """Block until the owner approves in Studio. Returns the Connect code (hold it in memory; do not print or save it)."""
        deadline = min(self._clock() + timeout, self.expires_at)
        while self._clock() < deadline:
            grant = self._db.call("GET", f"pair/{self.pid}/grant")
            if grant:
                code = open_grant(self._secret, grant)
                self.cancel()
                return code
            self._sleep(POLL_SECONDS)
        self.cancel()
        raise CloudError("the authorization link was not approved in time; run atalla.pairing.begin() again")

    def cancel(self) -> None:
        try:
            self._db.call("DELETE", f"pair/{self.pid}")
        except CloudError:
            pass


def begin(studio: str = STUDIO, *, config: dict | None = None, label: str | None = None, db=None, clock=time.time, sleep=time.sleep) -> Pairing:
    """Files a pairing request and returns a Pairing whose ``url`` the owner opens while signed in to Studio."""
    import platform

    from . import __version__

    config = config or fetch_config(studio)
    db = db or Database(config)
    secret = secrets.token_bytes(32)
    pid = pairing_id(secret)
    now = clock()
    owner = getattr(getattr(db, "identity", None), "uid", "") or ""
    if not owner and hasattr(db, "identity"):
        db.identity.token()
        owner = db.identity.uid
    request = {"owner": owner, "createdAt": int(now * 1000), "expiresAt": int((now + REQUEST_SECONDS) * 1000),
               "label": (label or f"notebook on {platform.node()[:40] or 'unknown host'}, SDK {__version__}")[:120]}
    db.call("PUT", f"pair/{pid}/req", request)
    return Pairing(db, secret, studio, now + REQUEST_SECONDS, clock, sleep)


__all__ = ["begin", "Pairing", "seal_grant", "open_grant", "pairing_id", "fetch_config", "CODE_PREFIX"]
