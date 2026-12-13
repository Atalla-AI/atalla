"""The three compatibility metrics, kept separate on purpose. Blocked and unknown count against readiness."""

from __future__ import annotations

import math

METRICS_SCHEMA = "atalla.compat-metrics/1"


def wilson(passed: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _ratio(num: int, den: int) -> dict:
    return {"numerator": num, "denominator": den, "value": round(num / den, 4) if den else None,
            "interval95": wilson(num, den)}


def safe_plan_coverage(results: list[dict]) -> dict:
    """A: scenarios classified as expected / all fixed scenarios. A blocked scenario counts only as a correct classification."""
    ok = sum(1 for r in results if r["actual"] == r["expected"])
    return {"metric": "A_safe_plan_coverage", "scope": "planner decisions on fixed fixtures; not an install or a GPU result",
            "target": ">=0.95", "failures": [r["id"] for r in results if r["actual"] != r["expected"]],
            **_ratio(ok, len(results))}


def native_readiness(catalog: list[dict], resolutions: dict[str, str]) -> dict:
    """B: required (operation, profile) cases whose metadata resolved / all required cases. Blocked and unknown are not ready."""
    required = [c for c in catalog if c.get("required", True)]
    ids = [c["id"] for c in required]
    ready = [i for i in ids if resolutions.get(i) == "READY"]
    blocked = [i for i in ids if resolutions.get(i) == "BLOCKED"]
    unknown = [i for i in ids if resolutions.get(i) not in {"READY", "BLOCKED"}]

    def part(select):
        sel = [c["id"] for c in required if select(c)]
        return _ratio(sum(1 for i in sel if resolutions.get(i) == "READY"), len(sel))
    return {"metric": "B_native_workload_readiness",
            "scope": "metadata resolution only (pip dry run); not an install, not a GPU result",
            "target": ">0.90", "blocked": blocked, "unknown": unknown,
            "minimal_native": part(lambda c: c["profile"] != "full-rapids"),
            "full_rapids": part(lambda c: c["profile"] == "full-rapids"),
            **_ratio(len(ready), len(ids))}


def gpu_first_attempt(attempts: list[dict]) -> dict:
    """C: unique (case, snapshot) first attempts that passed / all attempted. Retries never inflate it."""
    first: dict[tuple, dict] = {}
    for a in attempts:
        first.setdefault((a["case"], a["snapshot"]), a)
    passed = sum(1 for a in first.values() if a["passed"])
    snapshots = {a["snapshot"] for a in first.values()}
    enough = len(first) >= 20 and len(snapshots) >= 3
    return {"metric": "C_real_gpu_first_attempt", "scope": "founder-run GPU evidence only", "target": ">0.90",
            "distinct_snapshots": len(snapshots), "sufficient_sample": enough,
            "note": None if enough else "insufficient sample: need >=20 distinct cases across >=3 fresh snapshots",
            **_ratio(passed, len(first))}
