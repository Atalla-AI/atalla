"""Read-only dry-run planning with pip's own resolver, constrained so the baseline cannot move.

Every baseline distribution is pinned (`name==version`) in a constraints file from the first round, so pip cannot propose changing,
replacing or downgrading any of them; the resulting report is then checked by the same verifier as any other report. Nothing is installed:
`--dry-run` plus `--report`. Resolver failure, network failure, missing wheels, permissions and hardware errors are separate classes.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

from . import executor, policy, profiles
from .inventory import canon
from .sanitize import sanitize

NVIDIA_INDEX_URL = "https://pypi.nvidia.com"
DRY_RUN_TIMEOUT_S = 900


class RequestError(ValueError):
    """The requested requirements are not acceptable input."""


def check_requirements(requirements: list[str]) -> list[str]:
    if not requirements:
        raise RequestError("no requirements given")
    out = []
    for spec in requirements:
        if spec.lstrip().startswith("-"):
            raise RequestError(f"option-like requirement refused: {spec!r}")
        try:
            req = Requirement(spec)
        except InvalidRequirement as error:
            raise RequestError(f"invalid requirement {spec!r}") from error
        if req.url:
            raise RequestError(f"direct URL requirement refused: {req.name}")
        out.append(str(req))
    return out


def constraint_lines(snapshot: dict) -> list[str]:
    return [f"{canon(d['name'])}=={d['version']}" for d in sorted(snapshot["distributions"], key=lambda d: canon(d["name"]))]


def dry_run(snapshot: dict, requirements: list[str], *, runner=executor.default_runner, nvidia_index: bool = False,
            timeout: int = DRY_RUN_TIMEOUT_S, modeled: bool = False) -> dict:
    requirements = check_requirements(requirements)
    with tempfile.TemporaryDirectory() as folder:
        constraints, report = Path(folder) / "constraints.txt", Path(folder) / "report.json"
        constraints.write_text("\n".join(constraint_lines(snapshot)) + "\n")
        args = [sys.executable, "-m", "atalla.compatibility.guarded_pip", "install", "--dry-run", "--report", str(report), "--only-binary=:all:", "--no-input",
                "--disable-pip-version-check", "-c", str(constraints)]
        if nvidia_index:
            args += ["--extra-index-url", NVIDIA_INDEX_URL]
        if modeled:
            args.append("--ignore-installed")  # the host is NOT the target: report the whole closure instead of what this host happens to lack
        code, output = runner(args + requirements, timeout)
        if code != 0 or not report.exists():
            return {"status": "RESOLVER_FAILED", "failure_class": policy.classify_resolver_failure(output), "pip_exit": code,
                    "conflict": [sanitize(line, 300) for line in output.splitlines()
                                 if "conflict" in line.lower() or "requires" in line.lower() or line.startswith("ERROR")][:12],
                    "tail": sanitize(output, 1500)}
        try:
            return {"status": "REPORT", "report": json.loads(report.read_text())}
        except json.JSONDecodeError:
            return {"status": "RESOLVER_FAILED", "failure_class": "UNKNOWN", "pip_exit": code, "tail": "report is not valid JSON"}


def satisfied_by_baseline(snapshot: dict, report: dict) -> tuple[dict, list[str]]:
    """Modeled runs only: drop report entries that are exactly a baseline distribution (same name and version) - on the real target pip would
    not reinstall them. A same-name, different-version entry stays and is a real baseline change."""
    installed = {canon(d["name"]): d["version"] for d in snapshot["distributions"]}
    kept, dropped = [], []
    for entry in report.get("install", []):
        meta = entry.get("metadata", {}) if isinstance(entry, dict) else {}
        name, version = canon(str(meta.get("name", ""))), meta.get("version")
        if name and installed.get(name) == version:
            dropped.append(f"{name}=={version}")
        else:
            kept.append(entry)
    return {**report, "install": kept}, sorted(dropped)


def plan(snapshot: dict, requirements: list[str], *, runner=executor.default_runner, nvidia_index: bool = False, modeled: bool = False) -> dict:
    """dry run -> verify -> plan record. `install_allowed` is true only for an ACCEPT verdict.

    ``modeled=True`` means this host is not the target (for example a laptop resolving against an observed molab snapshot): the verdict is a
    prediction, labelled as such, and `install_allowed` stays false with no plan record (the installer would refuse it anyway: wrong environment).
    """
    requirements = check_requirements(requirements)
    resolved = dry_run(snapshot, requirements, runner=runner, nvidia_index=nvidia_index, modeled=modeled)
    satisfied: list[str] = []
    if modeled and resolved["status"] == "REPORT":
        resolved["report"], satisfied = satisfied_by_baseline(snapshot, resolved["report"])
    if resolved["status"] != "REPORT":
        return {"status": "RESOLVER_FAILED", "install_allowed": False, "requirements": requirements, "resolver": resolved,
                "baseline_fingerprints": snapshot.get("fingerprints")}
    verdict = policy.verify_plan(snapshot, resolved["report"], requirements, nvidia_index=nvidia_index)
    out = {"status": verdict.status, "install_allowed": verdict.status == policy.ACCEPT, "requirements": requirements,
           "verdict": verdict.as_dict(), "baseline_fingerprints": snapshot.get("fingerprints"),
           "explanation": [" -> ".join(v["chain"]) + f": {v['code']} ({v['detail']})" for v in verdict.violations][:20]}
    if modeled:
        out.update({"mode": "modeled", "install_allowed": False, "satisfied_by_baseline": satisfied,
                    "note": "predicted against an observed snapshot from another host; not a run in the target environment"})
        return out
    out["mode"] = "live"
    if verdict.status == policy.ACCEPT:
        out["plan_record"] = executor.make_plan_record(snapshot, resolved["report"], requirements, verdict)
        out["report"] = resolved["report"]
    return out


def plan_profile(snapshot: dict, name: str, **kw) -> dict:
    if name not in profiles.PROFILES or not profiles.PROFILES[name]["packages"]:
        raise RequestError(f"profile {name!r} has no installable packages")
    result = plan(snapshot, profiles.PROFILES[name]["packages"], **kw)
    result["profile"] = name
    result["profile_channel"] = profiles.PROFILES[name]["channel"]  # a plan never changes the channel
    return result
