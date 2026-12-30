"""The model worker reports how vLLM ended a reply ("length" when the token cap cut it), not a constant "stop"."""
from atalla.session import model_worker


class Model:
    provenance = "UNVERIFIED"
    engine = None

    def __init__(self, reason):
        self.reason = reason

    def stream(self, messages, max_tokens, temperature, request_id):
        yield from ("a", "b")

    def token_count(self, request_id):
        return 2

    def finish_reason(self, request_id):
        return self.reason


def generate(model):
    emitted = []
    return model_worker.handlers(model, {"model_id": "m"}, 0.1)["generate"](
        {"request_id": "req-fin-0001", "messages": [], "max_tokens": 2}, emitted.append), emitted


def test_length_is_reported_as_length():
    reply, emitted = generate(Model("length"))
    assert reply["finish_reason"] == "length" and reply["text"] == "ab" and len(emitted) == 2


def test_stop_and_unknown_end_as_stop():
    assert generate(Model("stop"))[0]["finish_reason"] == "stop"
    assert generate(Model(None))[0]["finish_reason"] == "stop"


def test_a_model_without_finish_reason_still_works():
    class Old:
        provenance = "UNVERIFIED"
        engine = None

        def stream(self, messages, max_tokens, temperature, request_id):
            yield "a"

    assert generate(Old())[0]["finish_reason"] == "stop"
