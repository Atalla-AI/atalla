"""Wheel admission, CPU only, on synthetic distributions."""
import hashlib
from importlib import metadata

import pytest

from atalla.inference import admission


def fake(tmp_path, monkeypatch, version, files):
    info = tmp_path / f"vllm-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {version}\n")
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    (info / "RECORD").write_text("".join(f"{name},,\n" for name in files))
    monkeypatch.setattr(admission.metadata, "distribution", lambda _n: metadata.PathDistribution(info))
    monkeypatch.setitem(admission.ADMITTED, "native", {"vllm/_C.so": hashlib.sha256(b"good").hexdigest()})


@pytest.mark.parametrize("version,files,want", [
    ("0.25.1+atalla.sm120.1", {"vllm/_C.so": b"good"}, None),
    ("0.25.1+atalla.sm120.1", {"vllm/_C.so": b"older build, same version"}, "differs"),
    ("0.25.1+atalla.sm120.1", {"vllm/_C.so": b"good", "vllm/_flash.so": b"x"}, "not in the admitted"),
    ("0.25.1+atalla.sm120.1", {}, "missing"),
    ("0.25.1", {"vllm/_C.so": b"good"}, "not the admitted build"),
])
def test_only_the_exact_native_modules_are_admitted(tmp_path, monkeypatch, version, files, want):
    fake(tmp_path, monkeypatch, version, files)
    problems = admission.check()
    assert (problems == []) if want is None else any(want in p for p in problems), problems


def _dist(root, name, version, body="x = 1\n"):
    import base64
    import hashlib

    info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    module = root / f"{name.replace('-', '_')}.py"
    module.write_text(body)
    digest = base64.urlsafe_b64encode(hashlib.sha256(body.encode()).digest()).rstrip(b"=").decode()
    (info / "RECORD").write_text(f"{module.name},sha256={digest},{len(body)}\n")
    return module


def test_a_second_copy_earlier_on_the_path_is_reported_as_shadowing(tmp_path):
    from atalla.inference import admission

    _dist(tmp_path / "venv", "torch", "2.11.0")
    _dist(tmp_path / "platform", "torch", "2.11.0")
    found = admission.report([str(tmp_path / "venv"), str(tmp_path / "platform")])["shadowed"]
    assert [c["location"].rsplit("/", 1)[1] for c in found["torch"]] == ["venv", "platform"]


def test_record_verification_reports_a_modified_file(tmp_path, monkeypatch):
    from atalla.inference import admission

    module = _dist(tmp_path, "demo-pkg", "1.0")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert admission.verify_record("demo-pkg") == {"checked": 1, "mismatched": []}
    module.write_text("x = 2\n")
    assert admission.verify_record("demo-pkg")["mismatched"] == ["demo_pkg.py"]
