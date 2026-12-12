"""The release tooling is part of the product: it decides what may be uploaded."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts" / "check_release.py")
check_release = importlib.util.module_from_spec(spec)
sys.modules["check_release"] = check_release
spec.loader.exec_module(check_release)


@pytest.mark.parametrize("tag, version", [("v0.1.0-alpha.2", "0.1.0a2"), ("v1.2.3-beta.1", "1.2.3b1"),
                                          ("v2.0.0-rc.4", "2.0.0rc4")])
def test_tag_to_version(tag, version):
    assert check_release.version_of_tag(tag) == version


@pytest.mark.parametrize("tag", ["0.1.0", "v0.1.0", "v0.1.0-alpha", "v0.1-alpha.1", "main", "v0.1.0-alpha.1; rm -rf /"])
def test_malformed_tags_are_refused(tag):
    with pytest.raises(SystemExit):
        check_release.version_of_tag(tag)


def test_repository_passes_its_own_release_checks():
    problems = []
    check_release.check_versions(problems)
    check_release.check_workflows(problems)
    assert problems == []


def test_release_workflow_cannot_publish_elsewhere():
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    for forbidden in check_release.FORBIDDEN_IN_WORKFLOWS:
        assert forbidden not in text
    assert "--verify-tag" in text and "--prerelease" in text
    assert text.count("contents: write") == 1


def test_workflow_guard_detects_a_dangerous_workflow(tmp_path, monkeypatch):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "release.yml").write_text(
        "name: r\non:\n  push:\n    tags: ['v*']\npermissions:\n  contents: write\njobs:\n  a:\n    runs-on: x\n"
        "    steps:\n      - uses: pypa/gh-action-pypi-publish@v1\n")
    monkeypatch.setattr(check_release, "ROOT", tmp_path)
    problems = []
    check_release.check_workflows(problems)
    joined = " ".join(problems)
    assert "pypa/gh-action-pypi-publish" in joined and "workflow_dispatch" in joined and "permissions" in joined
