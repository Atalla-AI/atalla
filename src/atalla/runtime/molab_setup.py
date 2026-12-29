"""The one GPU environment installer for a molab notebook: used by notebook 25, the paired runtime and Studio.

It provisions the hash-pinned RAPIDS overlay (``locks/rapids-26.12-cu13.txt``) into a plain directory under /marimo with ``pip --target``.
No virtual environment, no change to the platform's packages (checked before and after), no source builds.

States returned by :func:`status`: NOT_INSTALLED, INSTALLING, READY, FAILED, INTERRUPTED, UNTRUSTED (a folder without the matching lock
marker; never overwritten). Only READY permits GPU work. The overlay is published by one rename after verification, so a partial install
is never visible as an overlay. Nothing here imports a GPU library into the calling process.

    python -m atalla.runtime.molab_setup status|start|cancel
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

BASE = Path("/marimo")
ROOT = BASE / "atalla-setup"
OVERLAY = str(BASE / "atalla-rapids-26.12")
# overlays written by the a15 recovery notebook carry the same marker and are reused, never rewritten
EARLIER_OVERLAYS = (str(BASE / "atalla-rapids-a15"),)
LOCK = Path(__file__).parent / "locks" / "rapids-26.12-cu13.txt"
INDEX = "https://pypi.nvidia.com"
MARKER = ".atalla-lock-sha256"
# cuCIM is an add-on in its own folder, so the qualified RAPIDS overlay and its lock stay byte-for-byte what they were
CUCIM = str(BASE / "atalla-rapids-cucim")
CUCIM_LOCK = Path(__file__).parent / "locks" / "cucim-26.12-cu13.txt"
REQUIRED = ("cupy-cuda13x", "cudf-cu13", "cuml-cu13", "cugraph-cu13", "cuvs-cu13", "rmm-cu13")
MIN_FREE_GIB = 15


def lock_sha256() -> str:
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()


def _has_compiled(folder: Path) -> bool:
    """True when at least one compiled library is present. A folder restored from a snapshot can keep every .py file and the package metadata
    while losing all .so files; it then looks complete (marker, dist-info) and fails at the first native import."""
    for _root, _dirs, files in os.walk(folder):
        if any(name.endswith(".so") or ".so." in name for name in files):
            return True
    return False


def _trusted(overlay: Path) -> str | None:
    """None when the overlay is complete and matches the lock, else why not."""
    if overlay.is_symlink() or not overlay.is_dir():
        return "not a plain directory"
    marker = overlay / MARKER
    if not marker.is_file() or marker.read_text().strip() != lock_sha256():
        return "the lock marker is missing or does not match this SDK's lock"
    found = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower() for d in metadata.distributions(path=[str(overlay)]) if d.metadata["Name"]}
    missing = [name for name in REQUIRED if name not in found]
    if missing:
        return f"packages missing: {', '.join(missing)}"
    if not _has_compiled(overlay):
        return "no compiled libraries (.so) are present: the folder was restored without them; install again into a folder that is not synchronised"
    return None


def extras() -> list[str]:
    """Add-on overlays that are complete and match their lock. Their absence never blocks the main environment."""
    folder = Path(CUCIM)
    marker = folder / MARKER
    ok = not folder.is_symlink() and marker.is_file() and marker.read_text().strip() == hashlib.sha256(CUCIM_LOCK.read_bytes()).hexdigest()
    return [CUCIM] if ok else []


def _locked(root: Path) -> bool:
    try:
        with (root / "install.lock").open("r") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def _tail(path: Path, size: int = 1500) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - size))
            text = handle.read().decode(errors="replace")
    except OSError:
        return ""
    return re.sub(r"https?://\S+", "<url>", text)


def _record(root: Path) -> dict:
    try:
        return json.loads((root / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def status(overlay: str | None = None, root: Path = ROOT) -> dict:
    """Read-only. ``overlay`` names one folder; without it the default and the earlier a15 folder are considered."""
    candidates = [overlay] if overlay else [OVERLAY, *EARLIER_OVERLAYS]
    record = _record(root)
    answer = {"state": "NOT_INSTALLED", "overlay": candidates[0], "lock_sha256": lock_sha256(), "detail": None, "log_tail": _tail(root / "install.log")}
    for candidate in candidates:
        if Path(candidate).exists():
            problem = _trusted(Path(candidate))
            answer.update(state="READY" if problem is None else "UNTRUSTED", overlay=candidate, detail=problem)
            if problem is None:
                return {**answer, "extras": extras()}
    if answer["state"] == "UNTRUSTED":
        return answer
    if _locked(root):
        answer.update(state="INSTALLING", since=record.get("started"))
    elif record.get("state") == "RUNNING":
        answer.update(state="INTERRUPTED", detail="the installer ended without a result (sandbox restarted or process killed); start it again")
    elif record.get("state") == "FAILED":
        answer.update(state="FAILED", detail=record.get("error"))
    return answer


def start(overlay: str | None = None, root: Path = ROOT, command: list[str] | None = None) -> dict:
    """Start the installer detached. Never starts a second one and never overwrites an existing folder."""
    now = status(overlay, root)
    addon_only = now["state"] == "READY" and not Path(CUCIM).exists()
    if now["state"] in ("INSTALLING", "UNTRUSTED") or (now["state"] == "READY" and not addon_only):
        return {"started": False, **now}
    target = Path(now["overlay"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 2**30
    if free < MIN_FREE_GIB:
        return {"started": False, **now, "state": now["state"] if addon_only else "FAILED", "detail": f"only {free:.1f} GiB free; {MIN_FREE_GIB} GiB needed"}
    with (root / "install.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"started": False, **status(overlay, root)}
        with (root / "install.log").open("a") as log:
            log.write(f"\n--- installation attempt {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ---\n")
            log.flush()
            if not addon_only:
                (root / "state.json").write_text(json.dumps({"state": "RUNNING", "started": time.time()}))
            process = subprocess.Popen(command or [sys.executable, "-u", str(Path(__file__).resolve()), "addon" if addon_only else "run", str(target), str(root)],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},   # an overlay on the caller's path would look like a platform change
                                       pass_fds=(guard.fileno(),))   # the child holds the lock until it exits
        (root / "pid").write_text(str(process.pid))
    return {"started": True, **status(overlay, root), "state": "READY" if addon_only else "INSTALLING"}


def cancel(root: Path = ROOT) -> dict:
    """Stop a running installer. Downloads stay cached; the unpublished stage folder is removed."""
    if not _locked(root):
        return {"cancelled": False}
    try:
        os.killpg(int((root / "pid").read_text()), signal.SIGKILL)
    except (OSError, ValueError):
        return {"cancelled": False}
    for stage in root.glob("stage-*"):
        shutil.rmtree(stage, ignore_errors=True)
    (root / "state.json").write_text(json.dumps({"state": "FAILED", "error": "cancelled by request"}))
    return {"cancelled": True}


def _fingerprint() -> dict:
    return {d.metadata["Name"].lower(): d.version for d in metadata.distributions() if d.metadata["Name"]}


def verify(overlay: Path) -> None:
    """The publish gate: the canonical GPU suite through the same isolated workers a job uses. Every required library must PASS."""
    source = str(Path(__file__).resolve().parents[2])
    if source not in sys.path:
        sys.path.insert(0, source)   # this file runs as a script; this is the folder that holds its own ``atalla``
    from atalla import __version__
    from atalla.engines import gpu_suite, rapids

    worker = rapids.RapidsWorker(python=sys.executable, overlay=overlay, timeout=300)
    report = gpu_suite.run_suite(worker, rows=1_000, seed=42, run_id=f"setup-{os.getpid()}", source="IMPORTED_NOTEBOOK_EVIDENCE",
                                 sdk_version=__version__)
    passed = {o.library for o in report.operations if o.status == "PASS"}
    failed = [f"{o.library} {o.status} {o.error_code}" for o in report.operations if o.status == "FAIL"]
    missing = sorted({"cuDF", "CuPy", "RMM", "cuML", "cuGraph", "cuVS"} - passed)
    print(f"GPU check: {report.summary}", flush=True)
    if failed or missing:
        raise RuntimeError(f"GPU check did not pass: {failed or missing}")


def add_cucim(overlay: str, root: Path) -> bool:
    """Install the cuCIM add-on beside a READY overlay and publish it only if its GPU check matches the CPU reference."""
    stage = root / f"stage-cucim-{os.getpid()}"
    try:
        if Path(CUCIM).exists():
            return bool(extras())
        before = _fingerprint()
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(stage), "--cache-dir", str(root / "pip-cache"),
                        "--require-hashes", "--no-deps", "--only-binary=:all:", "--extra-index-url", INDEX, "-r", str(CUCIM_LOCK)],
                       check=True, timeout=900)
        source = str(Path(__file__).resolve().parents[2])
        if source not in sys.path:
            sys.path.insert(0, source)
        from atalla.engines import rapids

        worker = rapids.RapidsWorker(python=sys.executable, overlay=overlay, extra_overlays=(str(stage),), timeout=300)
        rapids.diagnostic("cucim", {}, worker)   # raises on a failed or mismatching GPU result
        if _fingerprint() != before:
            raise RuntimeError("platform packages changed")
        (stage / MARKER).write_text(hashlib.sha256(CUCIM_LOCK.read_bytes()).hexdigest() + "\n")
        os.rename(stage, CUCIM)
        print("cuCIM add-on READY", flush=True)
        return True
    except BaseException as error:
        shutil.rmtree(stage, ignore_errors=True)
        print(f"cuCIM add-on not installed ({type(error).__name__}): {str(error)[:200]}", flush=True)
        return False


def run(overlay: str, root: Path) -> int:
    """The installer process. Publishes ``overlay`` only after every check passed."""
    stage = root / f"stage-{os.getpid()}"
    try:
        for stale in root.glob("stage-*"):   # we hold the install lock, so any other stage is from a dead attempt
            shutil.rmtree(stale, ignore_errors=True)
        if sys.version_info[:2] != (3, 13):
            raise RuntimeError("Python 3.13 is required")
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True, timeout=30,
                             check=True).stdout.split()
        if gpu != ["12.0"]:
            raise RuntimeError("this lock is qualified only for one SM 12.0 GPU (RTX PRO 6000 Blackwell)")
        before = _fingerprint()
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(stage), "--cache-dir", str(root / "pip-cache"),
                        "--require-hashes", "--no-deps", "--only-binary=:all:", "--extra-index-url", INDEX, "-r", str(LOCK)],
                       check=True, timeout=3600)
        print("verifying each library on the GPU", flush=True)
        verify(stage)
        changed = sorted(k for k, v in before.items() if _fingerprint().get(k) != v)
        if changed:
            raise RuntimeError(f"platform packages changed: {changed[:10]}")
        (stage / MARKER).write_text(lock_sha256() + "\n")
        os.rename(stage, overlay)
        (root / "state.json").write_text(json.dumps({"state": "DONE", "finished": time.time()}))
        print("READY", flush=True)
        add_cucim(overlay, root)
        return 0
    except BaseException as error:
        shutil.rmtree(stage, ignore_errors=True)
        message = f"{type(error).__name__}: {error}"[:300]
        if isinstance(error, subprocess.CalledProcessError):
            message = f"a step failed with exit code {error.returncode}; see {root / 'install.log'}"
        (root / "state.json").write_text(json.dumps({"state": "FAILED", "error": message, "finished": time.time()}))
        print("FAILED:", message, flush=True)
        return 1


def main(argv: list[str]) -> int:
    action = argv[0] if argv else "status"
    if action == "run" and len(argv) == 3:
        return run(argv[1], Path(argv[2]))
    if action == "addon" and len(argv) == 3:
        return 0 if add_cucim(argv[1], Path(argv[2])) else 1
    if action not in ("status", "start", "cancel"):
        print("usage: python -m atalla.runtime.molab_setup status|start|cancel", file=sys.stderr)
        return 2
    print(json.dumps({"status": status, "start": start, "cancel": cancel}[action](), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
