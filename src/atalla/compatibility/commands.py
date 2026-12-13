"""Implementation of `atalla env ...`. Each function returns (payload, exit_code); exit codes: 0 ok, 2 invalid input, 3 refused."""

from __future__ import annotations

import json
from pathlib import Path

from . import executor, inventory, metrics, policy, profiles, schema, scenarios


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def snapshot(*, with_gpu: bool, pip_check: bool, output: Path | None):
    doc = inventory.collect_live(with_gpu=with_gpu, with_pip_check=pip_check)
    problems = schema.validate_snapshot(doc)
    if output:
        Path(output).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    summary = {k: doc[k] for k in ("schema", "source", "captured", "fingerprint", "duplicates", "unknown")}
    summary["distributions"] = len(doc["distributions"])
    return {"summary": summary, "problems": problems, "written": str(output) if output else None}, (2 if problems else 0)


def diff(before: Path, after: Path):
    a, b = _load(before), _load(after)
    bad = schema.validate_snapshot(a) + schema.validate_snapshot(b)
    if bad:
        return {"problems": bad}, 2
    result = inventory.diff(a, b)
    result["before"], result["after"] = a["fingerprint"], b["fingerprint"]
    return result, 0 if result["identical"] else 1


def plan(baseline: Path, report: Path, requested: list[str], extra_hosts: list[str], nvidia_index: bool = False,
         plan_out: Path | None = None):
    base, rep = _load(baseline), _load(report)
    bad = schema.validate_snapshot(base)
    if bad:
        return {"status": "BLOCKED", "problems": bad}, 2
    verdict = policy.verify_plan(base, rep, requested, hosts=policy.DEFAULT_HOSTS + tuple(extra_hosts), nvidia_index=nvidia_index)
    payload = verdict.as_dict()
    payload["baseline_fingerprint"] = base["fingerprint"]
    if verdict.status == policy.ACCEPT:
        payload["hashed_requirements"] = policy.hashed_requirements(rep)
        record = executor.make_plan_record(base, rep, requested, verdict)
        payload["plan_id"] = record["plan_id"]
        if plan_out:
            Path(plan_out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return payload, 0 if verdict.status == policy.ACCEPT else 3


def check_plan(plan_path: Path, current: Path, report: Path, requested: list[str], max_age: int):
    problems = executor.check_freshness(_load(plan_path), _load(current), _load(report), requested, max_age_s=max_age)
    return {"fresh": not problems, "problems": problems}, 0 if not problems else 3


def install(plan_path: Path, report: Path, requested: list[str], confirm: bool, max_age: int):
    result = executor.install(_load(plan_path), _load(report), requested, confirm=confirm, max_age_s=max_age)
    return result, {"INSTALLED": 0, "REFUSED": 3, "FAILED_CLEAN": 1, "DIRTY": 4}[result["status"]]


def verify(path: Path):
    problems = schema.validate_snapshot(_load(path))
    return {"valid": not problems, "problems": problems}, (2 if problems else 0)


def validate_evidence(path: Path, snapshot_path: Path | None, sdk_commit: str | None):
    snap = _load(snapshot_path) if snapshot_path else None
    problems = schema.validate_evidence(_load(path), snapshot=snap, sdk_commit=sdk_commit)
    return {"admissible": not problems, "problems": problems,
            "note": "admissible evidence is necessary, not sufficient: promotion is a separate gated decision"}, (2 if problems else 0)


def report(catalog: Path | None, resolutions: Path | None, attempts: Path | None):
    out = {"schema": metrics.METRICS_SCHEMA,
           "A": metrics.safe_plan_coverage(scenarios.run_all())}
    out["B"] = (metrics.native_readiness(_load(catalog), _load(resolutions)) if catalog and resolutions
                else {"metric": "B_native_workload_readiness", "value": None, "note": "no catalog/resolutions supplied"})
    out["C"] = metrics.gpu_first_attempt(_load(attempts) if attempts else [])
    return out, 0


def profile_manifest():
    return profiles.manifest(), 0
