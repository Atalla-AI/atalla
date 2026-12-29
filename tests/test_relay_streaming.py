"""Relay stream batching: first bytes at once, bounded coalescing, ordered/lossless bytes, terminal after pending data, abort, backpressure."""
import base64
import queue
import threading
import time

import pytest

pytest.importorskip("cryptography")

from atalla.runtime import cloud_worker as cloud  # noqa: E402
from tests.test_cloud_worker import MemoryRelay, code  # noqa: E402


class Upstream:
    """A response whose read1 yields scripted (delay, bytes) pieces, then b''."""
    status = 200

    def __init__(self, pieces):
        self.pieces, self.i = list(pieces), 0

    def read1(self, _n):
        if self.i >= len(self.pieces):
            return b""
        delay, data = self.pieces[self.i]
        self.i += 1
        time.sleep(delay)
        return data


class TimedRelay(MemoryRelay):
    def __init__(self, write_delay=0.0):
        super().__init__()
        self.write_delay, self.times = write_delay, []

    def call(self, method, path, value=None):
        if method == "PUT" and path.startswith("res/"):
            time.sleep(self.write_delay)
            self.times.append(time.monotonic())
        return super().call(method, path, value)


def frames(relay, seal, rid):
    out = []
    for k, v in sorted(relay.data.items()):
        if k.startswith(f"res/{rid}/"):
            f = seal.open(v, "res", rid, int(k.rsplit("/", 1)[1]))
            out.append((f["done"], base64.urlsafe_b64decode(f["data"] + "=" * (-len(f["data"]) % 4))))
    return out


def make(relay):
    seal = cloud.Seal(cloud.parse_code(code()))
    return seal, cloud.Worker(relay, seal, 1, "t")


def test_first_chunk_is_not_delayed_and_bytes_are_lossless_and_ordered():
    relay = TimedRelay(); seal, worker = make(relay)
    pieces = [(0, b"data: a\n\n")] + [(0.002, f"data: {i}\n\n".encode()) for i in range(40)]
    started = time.monotonic()
    worker._stream("req-stream-0001", Upstream(pieces), "text/event-stream", 0)
    got = frames(relay, seal, "req-stream-0001")
    assert b"".join(d for _, d in got) == b"".join(p for _, p in pieces)
    assert got[-1] == (True, b"") and all(not done for done, _ in got[:-1])
    assert relay.times[0] - started < 0.04           # no fixed delay before the first frame
    assert len(got) < len(pieces)                    # later fragments were coalesced (fewer writes than chunks)


def test_no_fixed_sleep_per_chunk_and_window_bounds_latency():
    relay = TimedRelay(); seal, worker = make(relay)
    pieces = [(0, b"x" * 10)] * 20
    t = time.monotonic(); worker._stream("req-stream-0002", Upstream(pieces), "text/event-stream", 0)
    assert time.monotonic() - t < 0.5                # the old loop slept 0.3 s after each of 20 chunks (6 s)


def test_flush_by_size_and_pending_bytes_precede_the_terminal_frame():
    relay = TimedRelay(); seal, worker = make(relay)
    big = [(0, b"a" * 4000)] * 6
    worker._stream("req-stream-0003", Upstream(big), "text/event-stream", 0)
    got = frames(relay, seal, "req-stream-0003")
    assert sum(len(d) for _, d in got) == 24000 and got[-1] == (True, b"")
    assert max(len(d) for _, d in got) <= cloud.STREAM_FLUSH_BYTES + 4000


def test_a_slow_database_applies_backpressure_without_losing_text():
    relay = TimedRelay(write_delay=0.05); seal, worker = make(relay)
    pieces = [(0, f"{i:04d}".encode()) for i in range(300)]
    worker._stream("req-stream-0004", Upstream(pieces), "text/event-stream", 0)
    got = frames(relay, seal, "req-stream-0004")
    assert b"".join(d for _, d in got) == b"".join(p for _, p in pieces) and got[-1][0]


def test_abort_stops_the_stream_without_a_hang_or_a_terminal_frame():
    relay = TimedRelay(); seal, worker = make(relay)
    pieces = [(0.02, b"tok")] * 500
    thread = threading.Thread(target=worker._stream, args=("req-stream-0005", Upstream(pieces), "text/event-stream", 0)); thread.start()
    time.sleep(0.15); worker.aborted.add("req-stream-0005"); thread.join(5)
    assert not thread.is_alive()
    got = frames(relay, seal, "req-stream-0005")
    assert not any(done for done, _ in got)


def test_multibyte_text_split_across_chunks_is_reassembled_bytewise():
    relay = TimedRelay(); seal, worker = make(relay)
    text = "héllo wörld ✓ 日本".encode()
    pieces = [(0, text[:2]), (0, text[2:5]), (0.001, text[5:9]), (0, text[9:])]
    worker._stream("req-stream-0006", Upstream(pieces), "text/event-stream", 0)
    assert b"".join(d for _, d in frames(relay, seal, "req-stream-0006")) == text


def test_chunks_before_the_first_text_are_sent_without_waiting():
    relay = TimedRelay(); seal, worker = make(relay)
    head, text = b"event: meta\ndata: {}\n\n", b"event: delta\ndata: {\"text\": \"Hi\"}\n\n"
    pieces = [(0, head), (0.02, text)] + [(0.001, b"event: delta\ndata: x\n\n")] * 30
    t = time.monotonic(); worker._stream("req-stream-0007", Upstream(pieces), "text/event-stream", 0)
    got = frames(relay, seal, "req-stream-0007")
    assert got[0][1] == head and got[1][1] == text           # the first text is its own frame, written right after it arrived
    assert relay.times[1] - t < 0.06
