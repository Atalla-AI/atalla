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


# Job names of release.yml. They are check runs of the tagged commit as well: the running one is necessarily unfinished while this verifier runs
# and the jobs of an earlier FAILED release attempt stay on the commit forever, so neither may block a retry. Only CI jobs (test, dist,
# release-rehearsal, dependency-review, ...) are required to pass; tests/test_release_tools.py keeps ci.yml free of these names.
RELEASE_JOB_NAMES = ("build", "attest", "release", "verify-published")


def is_release_job(name: str) -> bool:
    return name in RELEASE_JOB_NAMES or name.startswith("verify-published (")


def unfinished_or_failed(lines: list[str], own_run_id: str = "") -> list[str]:
    """Problems among ``name<TAB>status<TAB>conclusion<TAB>details_url`` lines. Release workflow jobs are excluded (see RELEASE_JOB_NAMES)."""
    runs = [line.split("\t") for line in lines if line.strip()]
    runs = [r for r in runs if not (own_run_id and f"/actions/runs/{own_run_id}/" in (r[3] if len(r) > 3 else "")) and not is_release_job(r[0])]
    if not runs:
        return ["the tagged commit has no recorded check runs"]
    return [f"{r[0]}: {r[1]}/{r[2]}" for r in runs if r[1] != "completed" or r[2] not in ("success", "skipped")]


def ci_problems(commit: str, repository: str) -> list[str]:
    done = subprocess.run(["gh", "api", f"repos/{repository}/commits/{commit}/check-runs", "--paginate", "--jq", ".check_runs[]|[.name,.status,.conclusion,.details_url]|@tsv"],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return [f"could not read check runs: {done.stderr.strip()[:200]}"]
    return unfinished_or_failed(done.stdout.splitlines(), os.environ.get("RUN_ID", ""))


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
