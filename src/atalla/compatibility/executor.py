"""Plan freshness and the guarded install step. Planning stays read-only; this is the only module that can change an environment,
and only with an explicit confirmation, a still-matching environment, a fresh plan and the exact verified artifacts.

Failure policy: nothing is ever rolled back or force-repaired. A failed or partial install is reported as DIRTY and the
operator is told to start a fresh platform session and take a new inventory.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import inventory, policy
from .sanitize import sanitize
from .schema import sha256_json

PLAN_SCHEMA = "atalla.env-plan/1"
DEFAULT_MAX_AGE_S = 3600
CLOCK_SKEW_S = 60  # a plan from the future by more than this is rejected as suspicious
INSTALL_TIMEOUT_S = 3600


def _now() -> datetime:
    return datetime.now(timezone.utc)


def make_plan_record(baseline: dict, report: dict, requested: list[str], verdict: policy.Verdict, *, now: datetime | None = None) -> dict:
    """The reviewable record of a verified plan. `plan_id` binds baseline identity, request and exact artifacts."""
    record = {"schema": PLAN_SCHEMA, "created": (now or _now()).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "requested": sorted(requested), "status": verdict.status,
              "baseline_fingerprints": baseline.get("fingerprints") or inventory.fingerprints(baseline),
              "artifact_digest": verdict.artifact_digest, "additions": verdict.additions}
    record["plan_id"] = sha256_json({k: record[k] for k in ("requested", "baseline_fingerprints", "artifact_digest")})
    return record


def check_freshness(plan: dict, current: dict, report: dict, requested: list[str], *, now: datetime | None = None,
                    max_age_s: int = DEFAULT_MAX_AGE_S) -> list[str]:
    """Problems that make an otherwise accepted plan unusable right now."""
    problems = []
    if plan.get("schema") != PLAN_SCHEMA or plan.get("status") != policy.ACCEPT:
        return ["plan is not an ACCEPT plan record"]
    try:
        age = ((now or _now()) - datetime.strptime(plan["created"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds()
    except (KeyError, ValueError):
        return ["plan has no valid creation time"]
    if age < -CLOCK_SKEW_S or age > max_age_s:
        problems.append(f"PLAN_STALE: plan is {int(age)}s old (limit {max_age_s}s)")
    live = current.get("fingerprints") or inventory.fingerprints(current)
    for part in ("versions", "metadata", "environment"):
        if plan["baseline_fingerprints"].get(part) != live.get(part):
            problems.append(f"ENV_CHANGED: {part} fingerprint differs from the environment the plan was made for")
    if sorted(requested) != plan["requested"]:
        problems.append("REQUEST_CHANGED: requirements differ from the planned ones")
    verdict = policy.verify_plan(current, report, requested)
    if verdict.status != policy.ACCEPT:
        problems.append(f"REVERIFY_FAILED: the report no longer verifies against the live environment ({verdict.status})")
    elif verdict.artifact_digest != plan["artifact_digest"]:
        problems.append("ARTIFACT_MISMATCH: wheel identities differ from the planned ones")
    return problems


def default_runner(args: list[str], timeout: int) -> tuple[int, str]:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603 - fixed argv, no shell
    except (OSError, subprocess.TimeoutExpired) as error:
        return 124, type(error).__name__
    return done.returncode, done.stdout + done.stderr


def install(plan: dict, report: dict, requested: list[str], *, confirm: bool, snapshotter=inventory.collect_live,
            runner=default_runner, now: datetime | None = None, max_age_s: int = DEFAULT_MAX_AGE_S) -> dict:
    """Statuses: REFUSED (nothing run), INSTALLED, FAILED_CLEAN (pip failed, environment unchanged), DIRTY (environment differs
    from the plan: stop, start a fresh session, re-inventory; nothing is rolled back)."""
    if not confirm:
        return {"status": "REFUSED", "problems": ["explicit confirmation is required to change this environment"]}
    before = snapshotter()
    problems = check_freshness(plan, before, report, requested, now=now, max_age_s=max_age_s)
    if problems:
        return {"status": "REFUSED", "problems": problems}
    lines = policy.hashed_requirements(report)
    with tempfile.TemporaryDirectory() as folder:
        requirements = Path(folder) / "requirements.txt"
        requirements.write_text("\n".join(lines) + "\n")
        code, output = runner([sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary=:all:",
                               "--no-input", "--disable-pip-version-check", "-r", str(requirements)], INSTALL_TIMEOUT_S)
    after = snapshotter()
    post = policy.verify_post_install(before, after, plan["additions"])
    tail = sanitize(output, 1500)
    if code == 0 and post["status"] == "CLEAN":
        return {"status": "INSTALLED", "post": post, "fingerprints": after.get("fingerprints"), "pip_tail": tail}
    if post["status"] == "UNCHANGED":
        return {"status": "FAILED_CLEAN", "pip_exit": code, "failure_class": policy.classify_resolver_failure(output),
                "post": post, "pip_tail": tail}
    return {"status": "DIRTY", "pip_exit": code, "post": post, "pip_tail": tail,
            "advice": "The environment differs from the plan. Do not run GPU operations. Start a fresh platform session, "
                      "re-run the inventory and re-plan. Nothing was rolled back."}
