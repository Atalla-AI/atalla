"""The request loop both GPU workers run. The supervisor talks to it over the process's stdin and stdout, nothing else can.

Operations run one at a time on the main thread (CUDA and vLLM stay on one thread); names in ``inline`` are answered on the reader thread so a
cancellation is not queued behind the work it cancels. Library output on stdout is moved to stderr so it cannot corrupt the protocol.
"""

from __future__ import annotations

import os
import queue
import threading

from .protocol import SessionError, receive, send


def channel():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    source = os.fdopen(os.dup(0), "rb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    return source, out


def serve(source, out, handlers: dict, inline: tuple = (), ready: dict | None = None) -> None:
    lock, pending = threading.Lock(), queue.Queue()

    def reply(message: dict) -> None:
        with lock:
            send(out, message)

    def run(message: dict) -> None:
        identifier = message.get("id")

        def emit(event: dict) -> None:
            reply({"id": identifier, "event": event})

        try:
            handler = handlers.get(message.get("op"))
            if handler is None:
                raise SessionError("BAD_REQUEST", f"unknown operation {message.get('op')!r}")
            reply({"id": identifier, "ok": True, "result": handler(dict(message.get("args") or {}), emit)})
        except SessionError as error:
            reply({"id": identifier, "ok": False, "code": error.code, "error": error.message})
        except MemoryError:   # cuDF/RMM raise this (or a subclass) on a full pool: this request fails, the worker and its objects stay
            reply({"id": identifier, "ok": False, "code": "OUT_OF_BUDGET", "error": "the GPU allocation failed; earlier objects are kept"})
        except Exception as error:
            code = "OUT_OF_BUDGET" if "out_of_memory" in str(error).lower() or "OutOfMemory" in type(error).__name__ else "FAILED"
            reply({"id": identifier, "ok": False, "code": code, "error": f"{type(error).__name__}: {str(error)[:400]}"})

    def read() -> None:
        while True:
            message = receive(source)
            if message is None:
                pending.put(None)
                # the supervisor is gone: finish the current operation if it is quick, then free the GPU whatever it is doing
                threading.Timer(30, lambda: os._exit(0)).start()
                return
            if message.get("op") in inline:
                run(message)
            else:
                pending.put(message)

    reply({"id": "ready", "ok": True, "result": ready or {}})
    threading.Thread(target=read, daemon=True).start()
    while (message := pending.get()) is not None:
        run(message)
