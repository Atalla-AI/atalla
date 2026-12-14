"""Compare the assets of a (draft or published) GitHub release with the locally built SHA256SUMS before it is made public.

    python3.13 scripts/verify_draft_release.py --tag v0.1.0-alpha.11 --repo Atalla-AI/atalla --dist dist

Reads the release with the GitHub CLI (token from the environment), checks the exact asset name set, sizes, and sha256 (the API `digest` when it is
present, otherwise by downloading the asset). Nothing is created, edited or deleted.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def gh(*args, binary=False):
    done = subprocess.run(["gh", *args], capture_output=True, check=False)
    if done.returncode:
        raise SystemExit(f"gh {' '.join(args[:3])} failed: {done.stderr.decode()[:300]}")
    return done.stdout if binary else done.stdout.decode()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--dist", required=True, type=Path)
    parser.add_argument("--expect-draft", action="store_true")
    args = parser.parse_args(argv)
    expected = {line.split("  ")[1]: line.split("  ")[0] for line in (args.dist / "SHA256SUMS").read_text().splitlines()}
    expected["SHA256SUMS"] = hashlib.sha256((args.dist / "SHA256SUMS").read_bytes()).hexdigest()
    release = json.loads(gh("release", "view", args.tag, "--repo", args.repo, "--json", "assets,isDraft,isPrerelease,tagName,targetCommitish"))
    problems = []
    if release["tagName"] != args.tag:
        problems.append("release tag differs")
    if args.expect_draft and not release["isDraft"]:
        problems.append("expected a draft")
    if not release["isPrerelease"]:
        problems.append("release is not marked as a prerelease")
    assets = {a["name"]: a for a in release["assets"]}
    if set(assets) != set(expected):
        problems.append(f"asset names differ: extra {sorted(set(assets) - set(expected))} missing {sorted(set(expected) - set(assets))}")
    for name, digest in expected.items():
        asset = assets.get(name)
        if not asset:
            continue
        local_size = (args.dist / name).stat().st_size
        if asset.get("size") != local_size:
            problems.append(f"{name}: size {asset.get('size')} != {local_size}")
        remote = (asset.get("digest") or "").removeprefix("sha256:")
        if not remote:
            remote = hashlib.sha256(gh("api", "-H", "Accept: application/octet-stream", f"repos/{args.repo}/releases/assets/{asset['id']}", binary=True)).hexdigest()
        if remote != digest:
            problems.append(f"{name}: remote sha256 differs from the locally built file")
    print(json.dumps({"tag": args.tag, "draft": release["isDraft"], "assets": sorted(assets), "problems": problems}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
