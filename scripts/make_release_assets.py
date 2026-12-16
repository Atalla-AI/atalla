"""Create the release metadata files next to the built wheel and sdist.

    python3.13 scripts/make_release_assets.py --dist dist --tag v0.1.0-alpha.14 --commit <40-hex> --run-id 123 --validation validation.json

Writes (hash scope stated, no circular hashes):
  compatibility-profiles.json   output of `atalla env profiles` (read-only, CPU)
  release-validation.json       what the workflow checked, passed in by the caller
  release-manifest.json         binds tag + commit + package/version to the sha256 and size of the wheel, sdist, validation and profiles files.
                                It does NOT hash itself or SHA256SUMS or release-descriptor.json.
  release-descriptor.json       the values a consumer pins (wheel sha256, RECORD digests, manifest sha256, official asset URLs)
  SHA256SUMS                    sha256 of every other file in dist/ (wheel, sdist, validation, profiles, manifest, descriptor)
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("atalla_release_standalone", ROOT / "src" / "atalla" / "compatibility" / "release.py")
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R  # the verifier is self-contained: loading it by path avoids importing the (heavy) atalla package
_spec.loader.exec_module(R)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--validation", required=True, type=Path, help="JSON written by the workflow with the checks it ran")
    parser.add_argument("--repository", default=R.REPOSITORY)
    args = parser.parse_args(argv)
    if not R.TAG.match(args.tag) or not R.COMMIT.match(args.commit) or not re.fullmatch(r"\d+", args.run_id):
        print("bad --tag/--commit/--run-id", file=sys.stderr)
        return 2
    dist = args.dist
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print("dist/ must contain exactly one wheel and one sdist", file=sys.stderr)
        return 2
    for stale in ("release-manifest.json", "SHA256SUMS", "release-descriptor.json"):
        if (dist / stale).exists():
            print(f"{stale} already exists; refusing to overwrite", file=sys.stderr)
            return 2
    wheel = R.inspect_wheel(wheels[0])
    expected_tag = "v" + re.sub(r"(\d+\.\d+\.\d+)(a|b|rc)(\d+)", lambda m: f"{m[1]}-{ {'a': 'alpha', 'b': 'beta', 'rc': 'rc'}[m[2]] }.{m[3]}", wheel["version"])
    if expected_tag != args.tag:
        print(f"tag {args.tag} does not match wheel version {wheel['version']}", file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location("atalla_profiles_standalone", ROOT / "src" / "atalla" / "compatibility" / "profiles.py")
    profiles_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = profiles_module
    spec.loader.exec_module(profiles_module)  # no imports of its own: the manifest is produced without installing or importing the SDK
    (dist / "compatibility-profiles.json").write_text(json.dumps(profiles_module.manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validation = json.loads(args.validation.read_text())
    validation.update({"schema": "atalla.release-validation/1", "tag": args.tag, "commit": args.commit, "gpu_validated": False})
    write_json(dist / "release-validation.json", validation)
    assets = [{"filename": p.name, "sha256": sha(p), "size": p.stat().st_size}
              for p in (wheels[0], sdists[0], dist / "release-validation.json", dist / "compatibility-profiles.json")]
    manifest = {"schema": R.MANIFEST_SCHEMA, "repository": args.repository, "package": R.PACKAGE, "version": wheel["version"], "tag": args.tag,
                "commit": args.commit, "python": "3.13", "assets": assets,
                "build": {"workflow": "release", "run_id": args.run_id, "runner": "ubuntu-24.04", "pure_python": True},
                "hash_scope": "assets above; this file, SHA256SUMS and release-descriptor.json are not listed here (no circular hashes)",
                "scope": {"gpu_validated": False, "cpu_alpha": True, "stable": False,
                          "statement": "CPU alpha. No GPU validation of any profile. Full RAPIDS compatibility with molab is blocked or unknown. No GPU dependency is installed."},
                "attestation": {"subject": "wheel and sdist", "verify": f"gh attestation verify <file> --repo {args.repository}"}}
    write_json(dist / "release-manifest.json", manifest)
    base = f"https://github.com/{args.repository}/releases/download/{args.tag}/"
    descriptor = {"schema": R.DESCRIPTOR_SCHEMA, "repository": args.repository, "package": R.PACKAGE, "tag": args.tag, "commit": args.commit,
                  "version": wheel["version"],
                  "wheel": {"filename": wheel["filename"], "url": base + wheel["filename"], "sha256": wheel["sha256"], "size": wheel["size"],
                            "record_sha256": wheel["record_sha256"], "rows_sha256": wheel["rows_sha256"]},
                  "manifest": {"filename": "release-manifest.json", "url": base + "release-manifest.json", "sha256": sha(dist / "release-manifest.json")}}
    problems = R.validate_descriptor(descriptor)
    if problems:
        print("descriptor invalid: " + ", ".join(problems), file=sys.stderr)
        return 2
    R.verify_manifest((dist / "release-manifest.json").read_bytes(), descriptor)
    write_json(dist / "release-descriptor.json", descriptor)
    names = sorted(p.name for p in dist.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (dist / "SHA256SUMS").write_text("".join(f"{sha(dist / n)}  {n}\n" for n in names), encoding="utf-8")
    print(json.dumps({"wheel": wheel["filename"], "sha256": wheel["sha256"], "manifest_sha256": descriptor["manifest"]["sha256"], "files": names + ["SHA256SUMS"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
