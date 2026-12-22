from atalla.engines.rapids_worker import last_stage, scrub_tail


def test_last_stage_names_where_the_child_stopped():
    assert last_stage("STAGE import\nSTAGE cluster\nSTAGE comms_init\n") == "comms_init"
    assert last_stage("") == "before import" and last_stage(None) == "before import"
    assert last_stage("noise only") == "before import"


def test_scrub_tail_is_short_single_line_and_redacted():
    raw = "\n".join(f"line {i}" for i in range(20)) + "\nopened /home/alice/.cache token=abc123 key=zzz \x00\x1b[31mred"
    tail = scrub_tail(raw)
    assert "\n" not in tail and len(tail) <= 600
    assert "alice" not in tail and "abc123" not in tail and "zzz" not in tail
    assert "/home/<user>" in tail and "<redacted>" in tail and "\x1b" not in tail
    assert "line 0" not in tail   # only the last lines


def test_result_line_is_found_among_stage_markers():
    out = 'STAGE import\nSTAGE comms_operation\n{"allreduce_ok": true}\nSTAGE destroy\n'
    lines = [line for line in out.splitlines() if line.startswith("{")]
    assert lines == ['{"allreduce_ok": true}']
