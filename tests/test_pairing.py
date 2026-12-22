import json

import pytest

import atalla
from atalla import pairing, studio
from atalla.runtime import cloud_worker

def make_code() -> str:
    def b64(b: bytes) -> str:
        return pairing._b64(b)

    data = {"u": "u" * 28, "s": "s" * 43, "k": b64(b"\x01" * 32), "d": "https://x-default-rtdb.firebaseio.com", "a": "AIza" + "A" * 35}
    return "atalla1." + b64(json.dumps(data).encode())


SECRET = bytes(range(32))
IV = bytes(range(100, 112))
# the same vector is asserted in atalla-studio's tests/pairing.test.ts: it pins HKDF/AES-GCM/AAD parity between Python and WebCrypto
GOLDEN = {"pid": "Yw3NKWbEM2aRElRIu7JbT_QSpJxzLbLIq8G4WBvXEN0", "iv": "ZGVmZ2hpamtsbW5v", "ct": "TNTIGcw1oRLfm99vx1_t_38ZiMNyxsFreh9HWA"}


class FakeDb:
    def __init__(self):
        self.store, self.calls = {}, []
        self.identity = type("I", (), {"uid": "nb-1", "token": lambda self: "t"})()

    def call(self, method, path, value=None):
        self.calls.append((method, path))
        if method == "PUT":
            self.store[path] = value
        elif method == "DELETE":
            self.store = {k: v for k, v in self.store.items() if not k.startswith(path)}
        else:
            return self.store.get(path)


def test_golden_vector_and_round_trip():
    assert pairing.pairing_id(SECRET) == GOLDEN["pid"]
    assert pairing.seal_grant(SECRET, "hello-vector", IV) == {"iv": GOLDEN["iv"], "ct": GOLDEN["ct"]}
    code = make_code()
    assert pairing.open_grant(SECRET, pairing.seal_grant(SECRET, code)) == code


def test_wrong_secret_or_non_code_plaintext_is_refused():
    grant = pairing.seal_grant(SECRET, make_code())
    with pytest.raises(cloud_worker.CloudError):
        pairing.open_grant(bytes(32), grant)
    with pytest.raises(cloud_worker.CloudError):
        pairing.open_grant(SECRET, pairing.seal_grant(SECRET, "not a connect code"))


def test_begin_files_a_short_request_and_wait_returns_the_decrypted_code_then_cleans_up():
    db, now = FakeDb(), [1000.0]
    p = pairing.begin("https://x.web.app", config={"apiKey": "k", "database": "https://d.firebaseio.com"}, db=db, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    request = db.store[f"pair/{p.pid}/req"]
    assert request["owner"] == "nb-1" and request["expiresAt"] - request["createdAt"] == 540_000 and len(request["label"]) <= 120
    assert p.url.startswith("https://x.web.app/app/authorize#") and "Pairing(<link hidden>)" == repr(p)
    secret = pairing._unb64(p.url.split("#")[1])
    assert pairing.pairing_id(secret) == p.pid
    calls_before = len(db.calls)
    db.store[f"pair/{p.pid}/grant"] = pairing.seal_grant(secret, make_code())
    assert p.wait(timeout=30) == make_code()
    assert ("DELETE", f"pair/{p.pid}") in db.calls and not db.store and len(db.calls) > calls_before


def test_wait_gives_up_at_the_deadline_without_hanging():
    db, now = FakeDb(), [0.0]
    p = pairing.begin("https://x.web.app", config={"apiKey": "k", "database": "https://d.firebaseio.com"}, db=db, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    with pytest.raises(cloud_worker.CloudError, match="not approved in time"):
        p.wait(timeout=20)
    assert now[0] <= 22 and not db.store


def test_studio_address_must_be_firebase_hosting():
    with pytest.raises(cloud_worker.CloudError):
        pairing.fetch_config("https://evil.example.com")
    with pytest.raises(cloud_worker.CloudError):
        pairing.fetch_config("http://x.web.app")


def test_login_authorize_uses_the_approved_code(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(cloud_worker, "status", lambda: {"state": "NOT_STARTED"})
    monkeypatch.setattr(cloud_worker, "start", lambda c: started.append(c) or {"state": "CONNECTED"})
    monkeypatch.setattr(cloud_worker, "ROOT", "/nonexistent-ro/x")
    monkeypatch.delenv(studio.ENV, raising=False)

    class P:
        url = "https://x.web.app/app/authorize#abc"
        def wait(self): return make_code()
    monkeypatch.setattr(pairing, "begin", lambda: P())
    assert atalla.login(authorize=True) == {"state": "CONNECTED"} and started == [make_code()]
    assert "authorize#abc" in capsys.readouterr().out and make_code() not in capsys.readouterr().out
