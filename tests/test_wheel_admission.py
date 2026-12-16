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
