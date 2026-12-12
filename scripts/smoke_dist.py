"""Install a built wheel or sdist into a throw-away --target folder and smoke-test it.

    python3.13 scripts/smoke_dist.py dist/atalla_ai-0.1.0a2-py3-none-any.whl
    python3.13 scripts/smoke_dist.py dist/atalla_ai-0.1.0a2.tar.gz [--no-deps] [--no-build-isolation]
    --deps-path DIR   extra import path for dependencies already installed elsewhere (use with --no-deps)

Everything runs in a clean child environment from an empty working directory, so the source tree
cannot be imported by accident. No virtual environment is created and nothing global is touched.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

PROBE = r'''
import importlib.metadata as md, json, sys
from pathlib import Path
import atalla
site = Path(sys.argv[1]).resolve()
out = {"file_inside_target": site in Path(atalla.__file__).resolve().parents}
dist = md.distribution("atalla-ai")
out["metadata"] = {"name": dist.metadata["Name"], "version": dist.version, "requires_python": dist.metadata["Requires-Python"],
                   "license": dist.metadata.get("License-Expression")}
out["version_matches_module"] = dist.version == atalla.__version__
GPU = ("cudf", "cupy", "cuvs", "rmm", "torch", "pylibcudf", "atalla_cuda")
out["gpu_modules_after_import"] = sorted(m for m in sys.modules if m.split(".")[0] in GPU)
from atalla import Dataset, Pipeline
from atalla.artifacts.manifest import verify_manifest
from atalla.capabilities import registry
work = Path(sys.argv[2]); work.mkdir()
(work / "t.csv").write_text("id,msg\n1,hello jane@example.org\n1,hello jane@example.org\n2,plain text\n3,\n")
result = (Pipeline(pipeline_id="smoke").load(Dataset.from_csv(work / "t.csv")).remove_duplicates()
          .redact_pii().validate().export("out.parquet").execute(work))
import polars as pl
rows = pl.read_parquet(work / "out.parquet")
out["pipeline"] = {"rows": rows.height, "backends": result["backends"], "duplicates": result["duplicates_removed"],
                   "masked": "jane@example.org" not in " ".join(x or "" for x in rows["msg"]),
                   "manifest_problems": verify_manifest(work / result["manifest"], work)}
caps = registry()
out["capabilities"] = {k: v["status"] for k, v in caps.items()}
out["gpu_modules_after_pipeline"] = sorted(m for m in sys.modules if m.split(".")[0] in GPU)
print("PROBE:" + json.dumps(out))
'''


def run(cmd, env, cwd, timeout=900):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)


def inspect_artifact(path: Path) -> dict:
    if path.suffix == ".whl":
        names = zipfile.ZipFile(path).namelist()
    else:
        names = tarfile.open(path).getnames()
    return {
        "has_license": any(n.endswith("/LICENSE") or n.endswith("licenses/LICENSE") for n in names),
        "has_notice": any(n.endswith("/NOTICE") or n.endswith("licenses/NOTICE") for n in names),
        "has_tests_in_wheel": path.suffix == ".whl" and any(n.startswith("tests/") for n in names),
        "stray": sorted(n for n in names if "__pycache__" in n or n.endswith((".pyc", ".parquet", ".csv", ".jsonl", ".env"))),
        "entry_points": path.suffix == ".whl" and any(n.endswith("entry_points.txt") for n in names),
        "files": len(names),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--no-deps", action="store_true")
    parser.add_argument("--no-build-isolation", action="store_true")
    parser.add_argument("--deps-path", default="")
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    problems = []
    content = inspect_artifact(artifact)
    for key in ("has_license", "has_notice"):
        if not content[key]:
            problems.append(f"artifact is missing {key[4:]}")
    if content["has_tests_in_wheel"] or content["stray"]:
        problems.append(f"unexpected files in the artifact: {content['stray'] or 'tests/'}")
    with tempfile.TemporaryDirectory(prefix="atalla-smoke-") as scratch:
        scratch = Path(scratch)
        site, home, empty = scratch / "site", scratch / "home", scratch / "cwd"
        home.mkdir(), empty.mkdir()
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "CUDA_VISIBLE_DEVICES": "",
               "ATALLA_CPU_ONLY": "1", "PYTHONDONTWRITEBYTECODE": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
               "PYTHONPATH": os.pathsep.join(p for p in [str(site), args.deps_path] if p)}
        # pip itself must see only the interpreter's own packages plus the optional deps path
        install = [sys.executable, "-m", "pip", "install", "--target", site, "--no-input"]
        install += ["--no-deps"] * args.no_deps + ["--no-build-isolation"] * args.no_build_isolation + [artifact]
        done = run(install, env, empty)
        if done.returncode:
            print(done.stdout[-1500:], done.stderr[-1500:])
            return print("FAIL: install", file=sys.stderr) or 1
        probe = run([sys.executable, "-c", PROBE, site, scratch / "work"], env, empty)
        line = next((x for x in probe.stdout.splitlines() if x.startswith("PROBE:")), None)
        if probe.returncode or not line:
            print(probe.stdout[-1500:], probe.stderr[-1500:])
            return print("FAIL: probe", file=sys.stderr) or 1
        result = json.loads(line[6:])
        if not result["file_inside_target"]:
            problems.append("atalla was not imported from the install target")
        if result["metadata"]["name"] != "atalla-ai" or not result["version_matches_module"]:
            problems.append("distribution metadata does not match the module")
        if result["metadata"]["requires_python"] != "<3.14,>=3.13":
            problems.append("requires-python is not >=3.13,<3.14")
        if result["gpu_modules_after_import"] or result["gpu_modules_after_pipeline"]:
            problems.append(f"GPU libraries were imported in CPU mode: {result['gpu_modules_after_pipeline']}")
        pipe = result["pipeline"]
        if (pipe["rows"], pipe["duplicates"], pipe["masked"], pipe["manifest_problems"], pipe["backends"]) != (
                3, 1, True, [], ["polars-cpu"]):
            problems.append(f"synthetic pipeline gave unexpected output: {pipe}")
        caps = result["capabilities"]
        if caps["polars"] != "AVAILABLE" or caps["duckdb"] != "AVAILABLE" or caps["cudf"] != "DISABLED":
            problems.append(f"capability detection is wrong in CPU-only mode: {caps}")
        cli = []
        for label, command in (("python -m atalla --help", [sys.executable, "-m", "atalla", "--help"]),
                               ("python -m atalla --version", [sys.executable, "-m", "atalla", "--version"]),
                               ("python -m atalla doctor", [sys.executable, "-m", "atalla", "doctor", "--json"])):
            ran = run(command, env, empty)
            cli.append({"command": label, "exit": ran.returncode})
            if ran.returncode:
                problems.append(f"{label} exited {ran.returncode}: {(ran.stderr or ran.stdout)[-300:]}")
        script = site / "bin" / "atalla"
        if script.exists():
            ran = run([sys.executable, script, "--help"], env, empty)
            cli.append({"command": "bin/atalla --help", "exit": ran.returncode})
            if ran.returncode:
                problems.append("the installed atalla script failed")
        else:
            problems.append("pip did not install the atalla console script")
    summary = {"artifact": artifact.name, "content": content, "probe": result, "cli": cli, "problems": problems}
    print(json.dumps(summary, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
