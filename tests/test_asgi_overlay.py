"""The overlay tool never leaves a broken folder behind and never installs the compiled packages the base environment owns."""
import subprocess
from types import SimpleNamespace

from atalla.runtime import asgi_overlay as ov


def test_probe_names_the_missing_pure_python_module_and_refuses_native_ones(monkeypatch, tmp_path):
    out = iter([SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'annotated_doc'"),
                SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'")])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: next(out))
    assert ov.probe(str(tmp_path)) == (False, "ModuleNotFoundError: No module named 'annotated_doc'", "annotated_doc")
    ok, line, missing = ov.probe(str(tmp_path))
    assert not ok and missing == "pydantic_core._pydantic_core"


def test_build_moves_an_existing_overlay_aside_and_never_adds_native_packages(monkeypatch, tmp_path):
    target = tmp_path / "api"; target.mkdir(); (target / "old.txt").write_text("x")
    installs = []
    monkeypatch.setattr(ov, "probe", lambda t, e="": (False, "ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'", "pydantic_core._pydantic_core"))
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: installs.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert ov.build(str(target)) == 3                                  # a native extension problem is reported, not "fixed" by installing it
    assert len(list(tmp_path.glob("api.aside-*"))) == 1 and (next(tmp_path.glob("api.aside-*")) / "old.txt").exists()
    assert all("pydantic-core" not in " ".join(c) and "pydantic_core" not in " ".join(c) for c in installs)
    assert all("--no-deps" in c and "--target" in c for c in installs)


def test_build_adds_exactly_the_named_dependency_then_succeeds(monkeypatch, tmp_path):
    answers = iter([(False, "No module named 'typing_inspection'", "typing_inspection"), (True, "ok 2.14", None)])
    monkeypatch.setattr(ov, "probe", lambda t, e="": next(answers))
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: seen.append(cmd[-1]) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert ov.build(str(tmp_path / "t")) == 0 and "typing-inspection" in seen
