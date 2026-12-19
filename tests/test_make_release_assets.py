import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from atalla.compatibility import release as R

ROOT = Path(__file__).resolve().parents[1]
# offline developer machines build with the already installed backend; CI (network) lets `build` create its own isolated environment
ISOLATION = [] if importlib.util.find_spec("hatchling") is None else ["--no-isolation"]
SCRIPT = ROOT / "scripts" / "make_release_assets.py"


@pytest.fixture(scope="module")
def dist(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    built = subprocess.run([sys.executable, "-m", "build", *ISOLATION, "--outdir", str(out), str(ROOT)], capture_output=True, text=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert built.returncode == 0, built.stderr[-600:]
    return out


def run(dist, *extra, tag="v0.1.0-alpha.19"):
    (dist.parent / "validation.json").write_text(json.dumps({"checks": {"tests": "passed"}}))
    return subprocess.run([sys.executable, str(SCRIPT), "--dist", str(dist), "--tag", tag, "--commit", "c" * 40, "--run-id", "42",
                           "--validation", str(dist.parent / "validation.json"), *extra], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})


def test_assets_are_consistent_and_not_circular(dist):
    done = run(dist)
    assert done.returncode == 0, done.stderr
    manifest = json.loads((dist / "release-manifest.json").read_text())
    descriptor = json.loads((dist / "release-descriptor.json").read_text())
    sums = dict(line.split("  ")[::-1] for line in (dist / "SHA256SUMS").read_text().splitlines())
    assert R.validate_descriptor(descriptor) == [] and descriptor["commit"] == "c" * 40
    assert {a["filename"] for a in manifest["assets"]} == {descriptor["wheel"]["filename"], "atalla_ai-0.1.0a19.tar.gz", "release-validation.json", "compatibility-profiles.json"}
    assert "release-manifest.json" not in {a["filename"] for a in manifest["assets"]} and "SHA256SUMS" not in sums
    for name, digest in sums.items():
        assert hashlib.sha256((dist / name).read_bytes()).hexdigest() == digest
    assert set(sums) == {p.name for p in dist.iterdir()} - {"SHA256SUMS"}
    assert sums["release-manifest.json"] == descriptor["manifest"]["sha256"]
    assert manifest["scope"]["gpu_validated"] is False and json.loads((dist / "release-validation.json").read_text())["gpu_validated"] is False
    assert json.loads((dist / "compatibility-profiles.json").read_text())["stable"] is None
    R.verify_manifest((dist / "release-manifest.json").read_bytes(), descriptor)


def test_refuses_overwrite_wrong_tag_and_bad_inputs(dist):
    assert "refusing to overwrite" in run(dist).stderr
    for p in ("release-manifest.json", "SHA256SUMS", "release-descriptor.json"):
        (dist / p).unlink()
    assert "does not match wheel version" in run(dist, tag="v0.1.0-alpha.6").stderr
    assert run(dist, tag="main").returncode == 2
    assert run(dist).returncode == 0
