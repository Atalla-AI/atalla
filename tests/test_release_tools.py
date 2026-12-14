"""The release tooling is part of the product: it decides what may be uploaded."""

import shutil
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
    assert text.count("contents: write") == 1 and "--draft" in text and "--latest=false" in text
    assert text.count("id-token: write") == 1 and text.count("attestations: write") == 1  # only the attest job


def _write_release(tmp_path, monkeypatch, body):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "release.yml").write_text(body)
    monkeypatch.setattr(check_release, "ROOT", tmp_path)
    problems = []
    check_release.check_workflows(problems)
    return " ".join(problems)


def test_oidc_is_confined_to_the_attest_job(tmp_path, monkeypatch):
    header = "name: r\non:\n  workflow_dispatch:\n    inputs: {tag: {required: true, type: string}}\npermissions:\n  contents: read\njobs:\n"
    release = "  release:\n    runs-on: x\n    permissions: {contents: write}\n    steps:\n      - run: echo hi\n"
    wrong = header + "  build:\n    runs-on: x\n    permissions: {contents: read, id-token: write}\n    steps:\n      - run: echo hi\n" + release
    assert "only the 'attest' job may request id-token" in _write_release(tmp_path, monkeypatch, wrong)
    broad = header + "  attest:\n    runs-on: x\n    permissions: {contents: write, id-token: write, attestations: write}\n    steps:\n      - run: echo hi\n" + release
    shutil.rmtree(tmp_path / ".github")
    joined = _write_release(tmp_path, monkeypatch, broad)
    assert "attest job must hold exactly" in joined and "only the 'release' job may hold contents: write" in joined


def test_other_workflows_may_not_request_oidc(tmp_path, monkeypatch):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text("name: c\non: push\npermissions:\n  id-token: write\njobs: {}\n")
    monkeypatch.setattr(check_release, "ROOT", tmp_path)
    problems = []
    check_release.check_workflows(problems)
    assert "id-token is only allowed in release.yml" in " ".join(problems)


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


# --- release-tag safeguard ----------------------------------------------------------------------------------
def _git(cwd, *args):
    import subprocess as sp

    return sp.run(["git", "-c", "user.email=t@example.org", "-c", "user.name=t", *args], cwd=cwd, capture_output=True, text=True, check=True)


def test_release_tag_must_be_on_the_default_branch(tmp_path):
    import subprocess as sp

    verify = tmp_path / "verify.py"
    verify.write_text((ROOT / "scripts" / "verify_release_tag.py").read_text())
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "f").write_text("1")
    _git(repo, "add", "f")
    _git(repo, "commit", "-q", "-m", "one")
    _git(repo, "tag", "v0.1.0-alpha.1")
    _git(repo, "switch", "-q", "-c", "side")
    (repo / "f").write_text("2")
    _git(repo, "commit", "-q", "-am", "side only")
    _git(repo, "tag", "v0.1.0-alpha.2")
    run = lambda tag: sp.run([sys.executable, str(verify), "--tag", tag, "--branch", "main"], cwd=repo, capture_output=True, text=True)
    assert run("v0.1.0-alpha.1").returncode == 0
    refused = run("v0.1.0-alpha.2")
    assert refused.returncode == 1 and "is not on main" in refused.stdout
    assert run("v9.9.9-alpha.1").returncode != 0  # missing tag


def test_the_release_runs_own_jobs_do_not_block_its_ci_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_release_tag", ROOT / "scripts" / "verify_release_tag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    own = "build\tin_progress\t\thttps://github.com/o/r/actions/runs/777/job/1"
    ci = "test\tcompleted\tsuccess\thttps://github.com/o/r/actions/runs/555/job/2"
    assert module.unfinished_or_failed([own, ci], "777") == []
    assert module.unfinished_or_failed([own, ci], "") == []  # release jobs are excluded by name even without the run id
    failed = "dist\tcompleted\tfailure\thttps://github.com/o/r/actions/runs/555/job/3"
    assert module.unfinished_or_failed([own, ci, failed], "777") == ["dist: completed/failure"]
    assert module.unfinished_or_failed([own], "777") == ["the tagged commit has no recorded check runs"]


def test_failed_earlier_release_attempts_do_not_block_a_retry_but_ci_failures_do():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_release_tag", ROOT / "scripts" / "verify_release_tag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ci = "test\tcompleted\tsuccess\thttps://github.com/o/r/actions/runs/555/job/2"
    old = ["build\tcompleted\tfailure\thttps://github.com/o/r/actions/runs/1/job/1", "build\tcompleted\tfailure\thttps://github.com/o/r/actions/runs/2/job/1",
           "verify-published (a)\tcompleted\tskipped\thttps://github.com/o/r/actions/runs/2/job/9", "attest\tcompleted\tskipped\thttps://github.com/o/r/actions/runs/2/job/8"]
    assert module.unfinished_or_failed([ci, *old], "3") == []
    assert module.unfinished_or_failed(old, "3") == ["the tagged commit has no recorded check runs"]  # release jobs alone are not CI
    assert module.unfinished_or_failed([ci.replace("success", "failure"), *old], "3") == ["test: completed/failure"]


def test_ci_workflow_has_no_job_named_like_a_release_job():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_release_tag", ROOT / "scripts" / "verify_release_tag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import re

    text = (ROOT / ".github/workflows/ci.yml").read_text()
    jobs = set(re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", text.split("jobs:", 1)[1], flags=re.M))
    assert jobs and not [j for j in jobs if module.is_release_job(j)], jobs
