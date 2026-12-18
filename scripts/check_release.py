"""Static release checks that need no network: version agreement, workflow safety, dependency licences.

    python3.13 scripts/check_release.py [--tag v0.1.0-alpha.2] [--licenses]
"""

import argparse
import importlib.metadata as md
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IN_WORKFLOWS = ["pypa/gh-action-pypi-publish", "twine ", "npm publish", "--clobber", "gh release delete", "gh release upload",
                          "pip upload", "testpypi", "test.pypi", "upload.pypi", "huggingface-cli upload",
                          "pull_request_target", "git tag", "git push"]
PYPI_WORKFLOW, PYPI_ACTION = "pypi.yml", "pypa/gh-action-pypi-publish"   # the one workflow that may publish to PyPI
COPYLEFT = re.compile(r"\b(A?GPL|SSPL|Commons Clause|Proprietary)\b", re.I)


def version_of_tag(tag: str) -> str:
    match = re.fullmatch(r"v(\d+\.\d+\.\d+)-(alpha|beta|rc)\.(\d+)", tag)
    if not match:
        raise SystemExit(f"tag {tag!r} is not vX.Y.Z-(alpha|beta|rc).N")
    return f"{match[1]}{ {'alpha': 'a', 'beta': 'b', 'rc': 'rc'}[match[2]] }{match[3]}"


def check_versions(problems, tag=None):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    module = re.search(r'__version__ = "([^"]+)"', (ROOT / "src/atalla/__init__.py").read_text())[1]
    changelog = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(), re.M)[1]
    if len({project["version"], module, changelog}) != 1:
        problems.append(f"version mismatch: pyproject {project['version']}, module {module}, changelog {changelog}")
    if tag and version_of_tag(tag) != project["version"]:
        problems.append(f"tag {tag} does not match package version {project['version']}")
    if project["requires-python"] != ">=3.13,<3.14":
        problems.append("requires-python changed; only 3.13 has been tested")
    if "gpu" in project.get("optional-dependencies", {}):
        problems.append("an unvalidated gpu extra is present")
    for needed in ("LICENSE", "NOTICE"):
        if not (ROOT / needed).is_file():
            problems.append(f"{needed} is missing")


def check_workflows(problems):
    import yaml

    for path in sorted((ROOT / ".github" / "workflows").glob("*.y*ml")):
        try:
            yaml.safe_load(path.read_text())
        except yaml.YAMLError as error:
            problems.append(f"{path.name} is not valid YAML: {str(error).splitlines()[0]}")
    for path in sorted((ROOT / ".github" / "workflows").glob("*.y*ml")):
        text = path.read_text()
        for bad in FORBIDDEN_IN_WORKFLOWS:
            if bad in text and not (bad == PYPI_ACTION and path.name == PYPI_WORKFLOW):
                problems.append(f"{path.name}: contains forbidden '{bad}'")
        if re.search(r"uses:\s*\S+@(?![0-9a-f]{40}\b)", text):
            problems.append(f"{path.name}: an action is not pinned to a commit SHA")
        if "id-token" in text and path.name not in ("release.yml", PYPI_WORKFLOW):
            problems.append(f"{path.name}: id-token is only allowed in release.yml (build attestation job) and pypi.yml")
        if path.name == PYPI_WORKFLOW and ("push:" in text or "pull_request" in text or "schedule:" in text or "password:" in text):
            problems.append(f"{path.name}: PyPI publishing must be manual and use trusted publishing, never a stored token")
        if "permissions:" not in text:
            problems.append(f"{path.name}: no explicit permissions")
    release = ROOT / ".github" / "workflows" / "release.yml"
    if release.exists():
        import yaml

        try:
            doc = yaml.safe_load(release.read_text())
        except yaml.YAMLError as error:
            problems.append(f"release.yml is not valid YAML: {str(error).splitlines()[0]}")
            return
        triggers = doc.get("on", doc.get(True))  # YAML 1.1 reads the key `on` as True
        if set(triggers) != {"workflow_dispatch"}:
            problems.append("release.yml must be triggered only by workflow_dispatch")
        if doc.get("permissions") != {"contents": "read"}:
            problems.append("release.yml: top-level permissions must be exactly contents: read")
        writers = [name for name, job in doc["jobs"].items() if (job.get("permissions") or {}).get("contents") == "write"]
        oidc = [name for name, job in doc["jobs"].items() if "id-token" in (job.get("permissions") or {})]
        if oidc != ["attest"]:
            problems.append(f"release.yml: only the 'attest' job may request id-token, found {oidc}")
        elif doc["jobs"]["attest"].get("permissions") != {"contents": "read", "id-token": "write", "attestations": "write"}:
            problems.append("release.yml: the attest job must hold exactly contents: read, id-token: write, attestations: write")
        if writers != ["release"]:
            problems.append(f"release.yml: only the 'release' job may hold contents: write, found {writers}")


def licences(problems):
    seen, queue, report = set(), ["atalla-ai"], []
    while queue:
        name = queue.pop().lower().replace("_", "-")
        if name in seen:
            continue
        seen.add(name)
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        meta = dist.metadata
        text = meta.get("License-Expression") or meta.get("License") or ""
        classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        label = (text.strip().splitlines() or [""])[0][:80] or "; ".join(c.split("::")[-1].strip() for c in classifiers) or "UNKNOWN"
        report.append((name, label))
        if COPYLEFT.search(label) and not re.search(r"\bLGPL\b", label):
            problems.append(f"{name}: licence '{label}' needs a human decision")
        for requirement in dist.requires or []:
            if "extra ==" not in requirement:
                queue.append(re.split(r"[ ;<>=!~\[(]", requirement, maxsplit=1)[0])
    print(f"checked licences of {len(report)} runtime distributions")
    for name, label in sorted(report):
        print(f"  {name:28s} {label}")
    unknown = [n for n, label in report if label == "UNKNOWN"]
    if unknown:
        print("  (no licence metadata:", ", ".join(unknown) + ")")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag")
    parser.add_argument("--licenses", action="store_true")
    args = parser.parse_args()
    problems: list[str] = []
    check_versions(problems, args.tag)
    check_workflows(problems)
    if args.licenses:
        licences(problems)
    print("\n".join(problems) or "release checks ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
