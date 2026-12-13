"""Frozen scenario fixtures for metric A. These are CPU simulations over a synthetic model of documented
metadata (labelled `emulated`); they test the planner's decisions, not any real environment."""

from __future__ import annotations

from .inventory import fingerprint, snapshot_from_versions
from .policy import ACCEPT, BLOCKED, UNVERIFIED, verify_plan

HOST = "https://files.pythonhosted.org/packages/ab/cd/"
SHA = "a" * 64


def model_baseline() -> dict:
    """A small emulated molab: torch -> cuda-toolkit[nvjitlink]==13.0.2 -> nvidia-nvjitlink==13.0.88.*."""
    rows = {
        "numpy": ("2.4.6", []), "polars": ("2.0.0", []), "pyarrow": ("26.0.0", []), "pandas": ("3.0.6", []),
        "numba": ("0.68.0", ["numpy>=1.24"]), "llvmlite": ("0.50.0", []), "duckdb": ("1.5.6", []),
        "torch": ("2.11.0", ['cuda-toolkit[nvjitlink]==13.0.2; platform_system == "Linux"', "numpy"]),
        "cuda-toolkit": ("13.0.2", ['nvidia-nvjitlink==13.0.88.*; extra == "nvjitlink"']),
        "nvidia-nvjitlink": ("13.0.88", []), "pip": ("25.3", []),
    }
    snap = snapshot_from_versions({k: v[0] for k, v in rows.items()}, source="emulated", python="3.13.11",
                                  abi="cp313", machine="x86_64", glibc="2.41", note="synthetic scenario model")
    snap["platform"]["os"] = "Linux"
    for d in snap["distributions"]:
        d["requires_dist"] = rows[d["name"]][1]
        d["provides_extra"] = ["nvjitlink"] if d["name"] == "cuda-toolkit" else []
    snap["unknown"] = ["active_extras"]
    snap["fingerprint"] = fingerprint(snap)
    return snap


def entry(name, version, requires=(), *, file=None, url=None, sha=SHA, extras=(), yanked=False, direct=False):
    file = file or f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    info = {"url": url or HOST + file}
    if sha:
        info["archive_info"] = {"hashes": {"sha256": sha}}
    return {"metadata": {"name": name, "version": version, "requires_dist": list(requires)}, "download_info": info,
            "is_direct": direct, "is_yanked": yanked, "requested_extras": list(extras), "requested": True}


def _report(*entries):
    return {"version": "1", "install": list(entries)}


def scenarios() -> list[dict]:
    S = []

    def add(sid, req, entries, expected, baseline=None):
        S.append({"id": sid, "requested": req, "report": _report(*entries), "expected": expected, "baseline": baseline})
    add("cupy-clean-add", ["cupy"], [entry("cupy", "14.1.1", ["numpy>=2"])], ACCEPT)
    add("torch-extra-nvjitlink-conflict", ["rapids-x"], [entry("rapids-x", "1", ["nvidia-nvjitlink>=13.4"])], "BLOCKED:UNSATISFIED_REQUIREMENT")
    add("nvjitlink-upgrade-attempt", ["rapids-x"], [entry("rapids-x", "1"), entry("nvidia-nvjitlink", "13.5.79")], "BLOCKED:BASELINE_CHANGED")
    add("polars-cap", ["cudf-like"], [entry("cudf-like", "26.8.1", ["polars<1.43"])], "BLOCKED:UNSATISFIED_REQUIREMENT")
    add("pyarrow-cap", ["cudf-like"], [entry("cudf-like", "26.8.1", ["pyarrow<24"])], "BLOCKED:UNSATISFIED_REQUIREMENT")
    add("pandas-cap", ["cudf-like"], [entry("cudf-like", "26.8.1", ["pandas<3.0.4"])], "BLOCKED:UNSATISFIED_REQUIREMENT")
    add("cuda-13.5-drift", ["x"], [entry("x", "1"), entry("cuda-toolkit", "13.5.1")], "BLOCKED:BASELINE_CHANGED")
    add("numpy-abi-cap", ["old-ext"], [entry("old-ext", "1", ["numpy<2"])], "BLOCKED:UNSATISFIED_REQUIREMENT")
    add("numba-downgrade", ["x"], [entry("x", "1"), entry("numba", "0.64.0")], "BLOCKED:BASELINE_CHANGED")
    add("duplicate-metadata", ["x"], [entry("x", "1"), entry("X", "1")], "BLOCKED:DUPLICATE_ENTRY")
    add("missing-new-dependency", ["x"], [entry("x", "1", ["ghost-lib>=1"])], "BLOCKED:MISSING_DEPENDENCY")
    add("cyclic-extras-terminate", ["a[x]"], [entry("a", "1", ['b[y]; extra == "x"'], extras=["x"]),
                                              entry("b", "1", ['a[x]; extra == "y"'])], ACCEPT)
    add("inactive-marker-ignored", ["x"], [entry("x", "1", ['win-only; sys_platform == "win32"'])], ACCEPT)
    add("inactive-extra-ignored", ["x"], [entry("x", "1", ['ghost; extra == "gpu"'])], ACCEPT)
    add("active-extra-missing", ["x[gpu]"], [entry("x", "1", ['ghost; extra == "gpu"'], extras=["gpu"])], "BLOCKED:MISSING_DEPENDENCY")
    add("invalid-version", ["x"], [entry("x", "not-a-version")], "BLOCKED:INVALID_VERSION")
    add("yanked-release", ["x"], [entry("x", "1", yanked=True)], "BLOCKED:YANKED")
    add("untrusted-host", ["x"], [entry("x", "1", url="https://evil.example/x-1-py3-none-any.whl")], "BLOCKED:UNTRUSTED_ORIGIN")
    add("http-downgrade", ["x"], [entry("x", "1", url="http://files.pythonhosted.org/x-1-py3-none-any.whl")], "BLOCKED:UNTRUSTED_ORIGIN")
    add("credentials-in-url", ["x"], [entry("x", "1", url="https://u:p@files.pythonhosted.org/x-1-py3-none-any.whl")], "BLOCKED:UNTRUSTED_ORIGIN")
    add("vcs-direct-url", ["x"], [entry("x", "1", direct=True, url="https://github.com/o/r.git")], "BLOCKED:UNTRUSTED_ORIGIN")
    add("sdist-not-wheel", ["x"], [entry("x", "1", file="x-1.tar.gz")], "BLOCKED:NOT_A_WHEEL")
    add("hash-missing", ["x"], [entry("x", "1", sha=None)], "BLOCKED:HASH_MISSING")
    add("baseline-reinstall", ["x"], [entry("x", "1"), entry("numpy", "2.4.6")], "BLOCKED:BASELINE_REPLACED")
    add("requested-not-provided", ["cupy"], [entry("other", "1")], "BLOCKED:MISSING_REQUESTED")
    add("request-outside-specifier", ["x>=2"], [entry("x", "1")], "BLOCKED:UNSATISFIED_REQUEST")

    broken = model_baseline()
    for d in broken["distributions"]:
        if d["name"] == "numba":
            d["requires_dist"] = ["numpy>=99"]
    broken["fingerprint"] = fingerprint(broken)
    add("preexisting-pip-check-failure-not-blamed", ["x"], [entry("x", "1")], ACCEPT, broken)

    unknown = model_baseline()
    for d in unknown["distributions"]:
        if d["name"] == "llvmlite":
            d["requires_dist"] = None
    unknown["fingerprint"] = fingerprint(unknown)
    add("unknown-baseline-metadata-never-proof", ["x"], [entry("x", "1")], UNVERIFIED, unknown)
    return S


def outcome(verdict) -> str:
    if verdict.status != BLOCKED:
        return verdict.status
    return "BLOCKED:" + sorted(verdict.codes())[0] if len(verdict.codes()) == 1 else \
        "BLOCKED:" + "+".join(sorted(verdict.codes()))


def run_all() -> list[dict]:
    results = []
    base = model_baseline()
    for s in scenarios():
        verdict = verify_plan(s["baseline"] or base, s["report"], s["requested"])
        got = outcome(verdict)
        match = got == s["expected"] or (s["expected"].startswith("BLOCKED:") and got.startswith("BLOCKED:")
                                         and s["expected"].split(":")[1] in got.split(":")[1].split("+"))
        results.append({"id": s["id"], "expected": s["expected"], "actual": s["expected"] if match else got,
                        "install_allowed": verdict.status == ACCEPT})
    return results
