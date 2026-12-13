"""Install-and-verify a release the way a user would, on an ephemeral CPU runner (never on a developer laptop, never in molab).

    python3.13 scripts/verify_release_install.py --descriptor release-descriptor.json --mode a|b [--local-dir dist]

--mode a  normal environment: `pip install <wheel>` resolving dependencies, then verify the installed files against the pinned descriptor.
--mode b  molab-like: first install ONLY the wheel's declared dependencies, then the exact verified wheel with
          `--no-deps --require-hashes --only-binary=:all:` (what the notebook bootstrap does), then verify.
--local-dir serves the assets from a folder instead of GitHub (pre-release rehearsal in CI); without it the real release URLs are used.
Both modes finish by running `atalla --help`, `atalla env --help`, an inventory snapshot and a plan on a fixture, and a CPU pipeline.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("atalla_release_standalone", ROOT / "src" / "atalla" / "compatibility" / "release.py")
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R  # the verifier is self-contained: loading it by path avoids importing the (heavy) atalla package
_spec.loader.exec_module(R)


def run(cmd, **kw):
    done = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    print("$", " ".join(str(c) for c in cmd[:6]), "->", done.returncode)
    if done.returncode:
        print(done.stdout[-1500:], done.stderr[-1500:])
    return done


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["a", "b"])
    parser.add_argument("--local-dir", type=Path)
    args = parser.parse_args(argv)
    args.descriptor = args.descriptor.resolve()
    args.local_dir = args.local_dir.resolve() if args.local_dir else None
    descriptor = json.loads(args.descriptor.read_text())
    problems = R.validate_descriptor(descriptor)
    if problems:
        print("descriptor invalid:", problems)
        return 2
    if args.local_dir:
        served = {descriptor["wheel"]["url"]: args.local_dir / descriptor["wheel"]["filename"], descriptor["manifest"]["url"]: args.local_dir / "release-manifest.json"}
        fetch = lambda url, limit: served[url].read_bytes()  # noqa: E731 - rehearsal only; hashes are still checked
    else:
        fetch = R.fetch_bytes
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path, info, manifest = R.download_and_verify(descriptor, tmp / "dl", fetch=fetch)
        print("verified download:", info["filename"], info["sha256"], "manifest commit", manifest["commit"])
        if args.mode == "a":
            target = descriptor["wheel"]["url"] if not args.local_dir else str(path)
            if run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", target]).returncode:
                return 1
        else:
            deps = [r for r in info["requires_dist"] if "extra ==" not in r]
            (tmp / "deps.txt").write_text("\n".join(deps) + "\n")
            if run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", tmp / "deps.txt"]).returncode:
                return 1
            requirements = R.check_requirements(info["requires_dist"], R.installed_versions())
            print("requirements before install:", json.dumps(requirements))
            if not requirements["ok"]:
                return 1
            command = R.install_command(path, info["sha256"], tmp / "req.txt")
            if run(command).returncode:
                return 1
        checks = []
        installed = subprocess.run([sys.executable, "-c", "import json,sys;from atalla.compatibility import release as R;"
                                    "print(json.dumps(R.verify_installed(json.load(open(sys.argv[1])),manifest_verified=True)))", str(args.descriptor)],
                                   capture_output=True, text=True, cwd=tmp)
        report = json.loads(installed.stdout) if installed.returncode == 0 else {"verified": False, "problems": [installed.stderr[-500:]]}
        print("installed verification:", json.dumps(report))
        if not report["verified"]:
            return 1
        version = run([sys.executable, "-c", "import importlib.metadata as m,atalla;print(m.version('atalla-ai'),atalla.__version__)"], cwd=tmp)
        checks.append(version.stdout.split() == [descriptor["version"]] * 2)
        for cmd in ([sys.executable, "-m", "atalla", "--help"], [sys.executable, "-m", "atalla", "env", "--help"]):
            checks.append(run(cmd, cwd=tmp).returncode == 0)
        snapshot = tmp / "snapshot.json"
        checks.append(run([sys.executable, "-m", "atalla", "env", "snapshot", "--no-gpu", "-o", snapshot], cwd=tmp).returncode == 0 and snapshot.exists())
        checks.append(run([sys.executable, "-m", "atalla", "env", "verify", snapshot], cwd=tmp).returncode == 0)
        smoke = (ROOT / "scripts" / "smoke_dist.py").read_text()
        probe = smoke[smoke.index("PROBE = r'''") + 12: smoke.index("'''", smoke.index("PROBE = r'''") + 12)]
        done = run([sys.executable, "-c", probe, str(Path(sys.prefix).resolve()), str(tmp / "work")], cwd=tmp)
        checks.append(done.returncode == 0 and "PROBE:" in done.stdout)
        if done.returncode == 0 and "PROBE:" in done.stdout:
            result = json.loads(done.stdout.split("PROBE:", 1)[1])
            checks.append(result["pipeline"]["rows"] > 0 and not result["pipeline"]["manifest_problems"] and not result["gpu_modules_after_pipeline"])
        print("checks:", checks)
        return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
