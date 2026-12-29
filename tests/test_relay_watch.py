"""Relay.watch is a wake-up hint over a streaming GET: it signals on written requests, ignores keep-alives and null puts, and reconnects."""
import http.server
import threading
import time

import pytest

pytest.importorskip("cryptography")

from atalla.runtime import cloud_worker as cloud  # noqa: E402
from tests.test_cloud_worker import code  # noqa: E402


class Sse(http.server.BaseHTTPRequestHandler):
    script = []
    hits = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        type(self).hits += 1
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for delay, chunk in type(self).script:
            time.sleep(delay); self.wfile.write(chunk); self.wfile.flush()


def serve(script):
    Sse.script, Sse.hits = script, 0
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Sse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def relay_for(server, monkeypatch):
    monkeypatch.setenv("ATALLA_RELAY_EMULATOR", "1")
    connect = cloud.parse_code(code(database=f"http://127.0.0.1:{server.server_address[1]}"))
    return cloud.Relay(connect, None)


def test_a_written_request_wakes_the_worker_but_keepalive_and_null_do_not(monkeypatch):
    server = serve([(0, b'event: put\ndata: {"path":"/","data":null}\n\n'), (0, b"event: keep-alive\ndata: null\n\n"),
                    (0.3, b'event: put\ndata: {"path":"/req-aaaa1111","data":{"iv":"x"}}\n\n'), (1.0, b"")])
    relay, wake, stop = relay_for(server, monkeypatch), threading.Event(), threading.Event()
    threading.Thread(target=relay.watch, args=(wake, stop), daemon=True).start()
    assert not wake.wait(0.15)             # null put and keep-alive are ignored
    assert wake.wait(2)                    # the request write wakes it
    stop.set(); server.shutdown()


def test_a_refused_listener_backs_off_and_never_raises(monkeypatch):
    server = serve([])
    server.shutdown(); server.server_close()    # nothing listens: connection refused
    relay, wake, stop = relay_for(server, monkeypatch), threading.Event(), threading.Event()
    thread = threading.Thread(target=relay.watch, args=(wake, stop), daemon=True); thread.start()
    time.sleep(0.4); stop.set(); thread.join(3)
    assert not thread.is_alive() and not wake.is_set()


def test_run_loop_wakes_early_from_an_idle_wait():
    class R:
        def __init__(self): self.watched = threading.Event(); self.n = 0
        def call(self, method, path, value=None):
            if path == "meta": return {"expiresAt": (time.time() + 7200) * 1000}
            if path == "req": self.n += 1; return None
            return None
        def watch(self, wake, stop): self.wake = wake; self.watched.set()
    relay = R(); seal = cloud.Seal(cloud.parse_code(code()))
    worker = cloud.Worker(relay, seal, 1, "t", clock=lambda: time.time() + 3600)   # idle (no recent request): the long poll interval applies
    stop = threading.Event(); out = []
    t = threading.Thread(target=lambda: out.append(worker.run({}, stop=stop))); t.start()
    relay.watched.wait(2); time.sleep(0.2); before = relay.n
    relay.wake.set(); time.sleep(0.3)
    assert relay.n > before                # polled again well inside the 2 s idle interval
    stop.set(); relay.wake.set(); t.join(5)
