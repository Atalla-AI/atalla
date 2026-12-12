"""Release-tag safeguard: the tag must name a commit that is on the default branch.

    python3.13 scripts/verify_release_tag.py --tag v0.1.0-alpha.3 [--branch origin/main] [--require-ci]

* The tagged commit must be an ancestor of the default branch (a tag on a side branch or an unreviewed commit is refused).
* With --require-ci (the release workflow), every completed check run on that commit must be `success` or `skipped`
  and at least one must exist (read through `gh api`, using the workflow's token). Nothing is created or pushed.
"""

import argparse
import json
import os
import subprocess
import sys


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def tag_commit(tag: str) -> str:
    done = git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")
    if done.returncode != 0:
        raise SystemExit(f"tag {tag!r} does not exist")
    return done.stdout.strip()


def on_branch(commit: str, branch: str) -> bool:
    if git("rev-parse", "--verify", branch).returncode != 0:
        raise SystemExit(f"branch {branch!r} is not available; fetch it (checkout fetch-depth 0)")
    return git("merge-base", "--is-ancestor", commit, branch).returncode == 0


def ci_problems(commit: str, repository: str) -> list[str]:
    done = subprocess.run(["gh", "api", f"repos/{repository}/commits/{commit}/check-runs", "--paginate", "--jq", ".check_runs[]|[.name,.status,.conclusion]|@tsv"],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return [f"could not read check runs: {done.stderr.strip()[:200]}"]
    runs = [line.split("\t") for line in done.stdout.splitlines() if line.strip()]
    if not runs:
        return ["the tagged commit has no recorded check runs"]
    return [f"{n}: {s}/{c}" for n, s, c in runs if s != "completed" or c not in ("success", "skipped")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--branch", default="origin/main")
    parser.add_argument("--require-ci", action="store_true")
    args = parser.parse_args(argv)
    commit = tag_commit(args.tag)
    problems = [] if on_branch(commit, args.branch) else [f"{args.tag} ({commit[:12]}) is not on {args.branch}"]
    if args.require_ci:
        problems += ci_problems(commit, os.environ.get("GITHUB_REPOSITORY", ""))
    print(json.dumps({"tag": args.tag, "commit": commit, "problems": problems}))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
