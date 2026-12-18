"""The REMOTE half of the molab bridge. The runtime sends this file's source, unchanged, through the official ``marimo pair execute`` and
appends one call: ``main(action, params)``. It is the only code that ever runs on the notebook host on behalf of Studio.

Rules (each is tested):
  * a fixed allowlist of actions; unknown actions are refused;
  * parameters are validated here as well as in the controller (types, ranges, id patterns, absolute paths under /marimo);
  * there is no shell, no eval, no arbitrary path, URL or command in any parameter;
  * GPU work runs in DETACHED worker processes in a clean environment (no inherited LD_LIBRARY_PATH: it makes cuCIM hang), so the notebook kernel
    stays free and a worker can be killed by process group;
  * state lives under ROOT as small JSON files; reads are size-bounded;
  * credentials never enter this file: the Hugging Face and Firebase credentials are not passed to the notebook host, and workers get a minimal
    environment.

The module is import-safe (no side effects); ``main`` prints one line ``ATALLA_BRIDGE <json>``.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid

PROTOCOL = 1
ROOT = "/marimo/atalla-bridge"
ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MODEL = re.compile(r"^[A-Za-z0-9_.-]{1,64}/[A-Za-z0-9_.-]{1,64}$")
REVISION = re.compile(r"^[0-9a-f]{40}$")
MAX_JSON = 200_000
MAX_POLL_BYTES = 60_000
CLEAN_ENV = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
ACTIONS = ("hello", "job_start", "job_status", "job_cancel", "chat_load", "chat_status", "chat_send", "chat_poll", "chat_cancel", "chat_unload",
           "provision_status", "provision_start", "provision_cancel")


class Refused(Exception):
    pass


def _under_marimo(path) -> str:
    if not isinstance(path, str) or not path.startswith("/marimo/") or ".." in path.split("/") or len(path) > 200 or "\x00" in path:
        raise Refused("paths must be absolute, under /marimo, without '..'")
    return path


def _config(params) -> dict:
    """Environment of the SDK on this host: optional source tree and overlay folders (all absolute, under /marimo)."""
    config = params.get("config") or {}
    return {"sdk_src": _under_marimo(config["sdk_src"]) if config.get("sdk_src") else None,
            "overlay": _under_marimo(config["overlay"]) if config.get("overlay") else None,
            "extra_overlays": [_under_marimo(p) for p in (config.get("extra_overlays") or [])][:4]}


def _write(path, value) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}.tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle)
    os.replace(temporary, path)


def _read(path, default=None):
    try:
        if os.path.getsize(path) > MAX_JSON:
            return default
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        with open(f"/proc/{int(pid)}/stat") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError, TypeError):
        return False


def _clean_env(extra=None) -> dict:
    env = {key: os.environ[key] for key in CLEAN_ENV if key in os.environ}
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env.update(extra or {})
    return env


def _smi() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.strip().split(",")
        name, cap, total, used, driver = [part.strip() for part in out]
        return {"name": name, "compute_capability": cap, "memory_total_mib": int(total), "memory_used_mib": int(used), "driver": driver}
    except Exception:
        return {}


def _versions() -> dict:
    import importlib.metadata as metadata

    found = {}
    for name in ("atalla-ai", "vllm", "torch", "numpy", "numba", "cudf-cu13", "cupy-cuda13x", "transformers"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _setup(config):
    """The SDK's installer module on this host, or None when the released SDK is absent or older than the installer."""
    if config["sdk_src"] and config["sdk_src"] not in sys.path:
        sys.path.insert(0, config["sdk_src"])
    try:
        from atalla.runtime import molab_setup
    except ImportError:
        return None
    return molab_setup


def _setup_status(params):
    config = _config(params)
    module = _setup(config)
    if module is None:
        return {"state": "SDK_MISSING", "detail": "install the released atalla-ai wheel (0.1.0a16 or later) in the notebook first"}
    return module.status(config["overlay"])


def provision_status(params):
    return _setup_status(params)


def provision_start(params):
    config = _config(params)
    module = _setup(config)
    if module is None:
        return {"started": False, **_setup_status(params)}
    if _running_job() or _chat_alive()[1]:
        return {"started": False, "state": "BUSY", "detail": "a GPU job or the model is running"}
    return module.start(config["overlay"])


def provision_cancel(params):
    module = _setup(_config(params))
    return module.cancel() if module else {"cancelled": False}


# -- actions --------------------------------------------------------------------------------------------------------------------------------
def hello(params):
    chat = _read(f"{ROOT}/chat/status.json", {})
    return {"protocol": PROTOCOL, "python": sys.version.split()[0], "cpus_visible": len(os.sched_getaffinity(0)), "gpu": _smi(),
            "versions": _versions(), "agent_sha256": params.get("agent_sha256"), "chat_worker_alive": _alive(chat.get("pid")) if chat else False,
            "setup": _setup_status(params)}


ANALYTICS_RUNNER = r'''
import json, os, sys, time, traceback
job = sys.argv[1]
spec = json.load(open(job + "/job.json"))
state = lambda **kw: json.dump({**json.load(open(job + "/state.json")), **kw}, open(job + "/state.tmp", "w")) or os.replace(job + "/state.tmp", job + "/state.json")
try:
    if spec["sdk_src"]:
        sys.path.insert(0, spec["sdk_src"])
    from atalla.engines import rapids as R, gpu_suite as S
    worker = R.RapidsWorker(python=sys.executable, overlay=spec["overlay"], extra_overlays=tuple(spec["extra_overlays"]), timeout=240)
    report = S.run_suite(worker, rows=spec["rows"], seed=spec["seed"], run_id=spec["job_id"], source="LIVE_GPU_JOB")
    open(job + "/report.tmp", "w").write(report.model_dump_json(by_alias=True))
    os.replace(job + "/report.tmp", job + "/report.json")
    state(state="done", finished=time.time())
except BaseException as error:
    state(state="failed", finished=time.time(), error=type(error).__name__ + ": " + str(error)[:300])
'''


def _running_job():
    base = f"{ROOT}/jobs"
    for name in os.listdir(base) if os.path.isdir(base) else []:
        state = _read(f"{base}/{name}/state.json", {})
        if state.get("state") == "running" and _alive(state.get("pid")):
            return name
    return None


def job_start(params):
    if params.get("kind") != "analytics":
        raise Refused("unknown job kind")
    rows, seed = params.get("rows"), params.get("seed", 42)
    if not isinstance(rows, int) or isinstance(rows, bool) or not 1_000 <= rows <= 200_000:
        raise Refused("rows must be an integer 1000..200000")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**31:
        raise Refused("seed out of range")
    if _running_job():
        return {"accepted": False, "reason": "BUSY", "message": "an analytics job is already running"}
    config = _config(params)
    setup = _setup_status(params)
    if setup["state"] != "READY":
        return {"accepted": False, "reason": "GPU_ENVIRONMENT_NOT_READY", "message": f"the RAPIDS environment is {setup['state']}; prepare it first"}
    config["overlay"] = setup["overlay"]
    config["extra_overlays"] = config["extra_overlays"] or setup.get("extras", [])
    job_id = uuid.uuid4().hex[:16]
    job = f"{ROOT}/jobs/{job_id}"
    os.makedirs(job)
    _write(job + "/job.json", {"job_id": job_id, "kind": "analytics", "rows": rows, "seed": seed, **config})
    process = subprocess.Popen([sys.executable, "-I", "-c", ANALYTICS_RUNNER, job], env=_clean_env(), stdout=subprocess.DEVNULL,
                               stderr=open(job + "/worker.log", "w"), start_new_session=True, cwd=job)
    _write(job + "/state.json", {"state": "running", "pid": process.pid, "started": time.time(), "kind": "analytics", "rows": rows, "seed": seed})
    return {"accepted": True, "job_id": job_id}


def _job_dir(params) -> str:
    job_id = params.get("job_id")
    if not isinstance(job_id, str) or not ID.match(job_id):
        raise Refused("bad job id")
    return f"{ROOT}/jobs/{job_id}"


def job_status(params):
    job = _job_dir(params)
    state = _read(job + "/state.json")
    if state is None:
        return {"found": False}
    if state.get("state") == "running" and not _alive(state.get("pid")):
        state = {**state, "state": "failed", "error": "the worker process ended without a report"}
        _write(job + "/state.json", state)
    result = {"found": True, "state": state.get("state"), "started": state.get("started"), "finished": state.get("finished"),
              "error": state.get("error"), "now": time.time()}
    if state.get("state") == "done":
        result["report"] = _read(job + "/report.json")
    return result


def job_cancel(params):
    job = _job_dir(params)
    state = _read(job + "/state.json")
    if not state or state.get("state") != "running":
        return {"cancelled": False}
    try:
        os.killpg(int(state["pid"]), signal.SIGKILL)
    except OSError:
        pass
    _write(job + "/state.json", {**state, "state": "cancelled", "finished": time.time()})
    return {"cancelled": True}


CHAT_WORKER = r'''
import json, os, sys, time, traceback
root = sys.argv[1]; spec = json.load(open(root + "/spec.json"))
status = lambda **kw: (json.dump({"pid": os.getpid(), "ts": time.time(), **kw}, open(root + "/status.tmp", "w")), os.replace(root + "/status.tmp", root + "/status.json"))
engine = None
try:
    if spec["sdk_src"]:
        sys.path.insert(0, spec["sdk_src"])
    status(state="MODEL_LOADING", model_id=spec["model_id"])
    from atalla.inference import models
    from atalla.inference.config import InferenceConfig
    from atalla.inference.engine import VllmEngine
    from atalla.inference.protocol import ChatRequest
    config = InferenceConfig(model_id=spec["model_id"], revision=spec["revision"], dtype=spec["dtype"], max_model_len=spec["max_model_len"],
                             gpu_memory_utilization=spec["gpu_memory_utilization"], max_num_seqs=1)
    engine = VllmEngine(config)
    engine.load()
    info = {"model_id": spec["model_id"], "revision": spec["revision"], "dtype": spec["dtype"], "max_model_len": spec["max_model_len"],
            "attention_backend": config.attention_backend}
    status(state="READY", **info)
    last = 0.0
    while True:
        if os.path.exists(root + "/unload"):
            break
        pending = sorted(n for n in os.listdir(root + "/inbox") if n.endswith(".json")) if os.path.isdir(root + "/inbox") else []
        if not pending:
            if time.time() - last > 2:
                status(state="READY", **info); last = time.time()
            time.sleep(0.1); continue
        name = pending[0]; path = root + "/inbox/" + name
        rid = name[:-5]
        try:
            request = ChatRequest(**json.load(open(path)))
        except Exception as error:
            os.replace(path, root + "/inbox/" + rid + ".rejected")
            open(root + "/outbox/" + rid + ".jsonl", "a").write(json.dumps({"done": True, "finish": "error", "error": "invalid request: " + type(error).__name__}) + "\n")
            continue
        os.remove(path)
        status(state="GENERATING", request_id=rid, **info)
        out = open(root + "/outbox/" + rid + ".jsonl", "a", buffering=1)
        count = 0
        try:
            for delta in engine.stream(request):
                if os.path.exists(root + "/cancel/" + rid):
                    engine.cancel(rid)
                out.write(json.dumps({"i": delta.index, "t": delta.text}) + "\n"); count += 1
            finish = "cancelled" if engine.was_cancelled(rid) else (engine.finish_reason(rid) or "stop")
            if request.dataset_ids and finish != "cancelled":   # structured output: guided JSON, one proposal at most; the controller re-validates it
                try:
                    proposals = engine.propose(request)
                    out.write(json.dumps({"proposals": [{"tool": p.tool, "arguments": p.arguments} for p in proposals[:1]]}) + "\n")
                except BaseException as error:
                    out.write(json.dumps({"proposals": [], "proposal_error": type(error).__name__}) + "\n")
            out.write(json.dumps({"done": True, "finish": finish, "tokens": count}) + "\n")
        except BaseException as error:
            out.write(json.dumps({"done": True, "finish": "error", "error": type(error).__name__ + ": " + str(error)[:200]}) + "\n")
        out.close()
        status(state="READY", **info)
    status(state="OFFLINE", detail="unloading")
except BaseException as error:
    status(state="ERROR", error=type(error).__name__ + ": " + str(error)[:300])
finally:
    try:
        if engine is not None:
            engine.close()
    except BaseException:
        pass
    try:
        status(state="OFFLINE", detail="worker ended")
    except BaseException:
        pass
'''
CHAT_ROOT = f"{ROOT}/chat"


def _chat_alive():
    status = _read(f"{CHAT_ROOT}/status.json")
    return status, bool(status and _alive(status.get("pid")))


def chat_load(params):
    model_id, revision, dtype = params.get("model_id"), params.get("revision"), params.get("dtype", "float16")
    if not isinstance(model_id, str) or not MODEL.match(model_id) or not isinstance(revision, str) or not REVISION.match(revision):
        raise Refused("model id and a 40-hex revision are required")
    if dtype not in ("float16", "bfloat16"):
        raise Refused("dtype")
    length, utilization = params.get("max_model_len", 4096), params.get("gpu_memory_utilization", 0.45)
    if not isinstance(length, int) or not 128 <= length <= 8192 or not isinstance(utilization, (int, float)) or not 0.05 <= utilization <= 0.5:
        raise Refused("max_model_len 128..8192 and gpu_memory_utilization 0.05..0.5")
    _, alive = _chat_alive()
    if alive:
        return {"accepted": False, "reason": "ALREADY_LOADED"}
    if _running_job():
        return {"accepted": False, "reason": "BUSY", "message": "an analytics job is using the GPU; sequential use is enforced"}
    for name in ("inbox", "outbox", "cancel"):
        os.makedirs(f"{CHAT_ROOT}/{name}", exist_ok=True)
        for old in os.listdir(f"{CHAT_ROOT}/{name}"):
            os.remove(f"{CHAT_ROOT}/{name}/{old}")
    if os.path.exists(f"{CHAT_ROOT}/unload"):
        os.remove(f"{CHAT_ROOT}/unload")
    spec = {"model_id": model_id, "revision": revision, "dtype": dtype, "max_model_len": length, "gpu_memory_utilization": float(utilization),
            "sdk_src": _config(params)["sdk_src"]}
    _write(f"{CHAT_ROOT}/spec.json", spec)
    extra = {"PYTHONPATH": spec["sdk_src"]} if spec["sdk_src"] else {}
    process = subprocess.Popen([sys.executable, "-c", CHAT_WORKER, CHAT_ROOT], env=_clean_env({**extra, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}),
                               stdout=subprocess.DEVNULL, stderr=open(f"{CHAT_ROOT}/worker.log", "w"), start_new_session=True, cwd=CHAT_ROOT)
    _write(f"{CHAT_ROOT}/status.json", {"pid": process.pid, "ts": time.time(), "state": "MODEL_LOADING", "model_id": model_id})
    return {"accepted": True, "pid_known": True}


def chat_status(params):
    status, alive = _chat_alive()
    if not status:
        return {"state": "OFFLINE", "alive": False}
    state = status.get("state") if alive else ("ERROR" if status.get("state") == "ERROR" else "OFFLINE")
    stale = time.time() - float(status.get("ts", 0))
    return {"state": state, "alive": alive, "heartbeat_age_s": round(stale, 1), "model_id": status.get("model_id"), "revision": status.get("revision"),
            "dtype": status.get("dtype"), "max_model_len": status.get("max_model_len"), "attention_backend": status.get("attention_backend"),
            "error": status.get("error"), "gpu": _smi()}


def chat_send(params):
    request = params.get("request")
    if not isinstance(request, dict) or not isinstance(request.get("request_id"), str) or not ID.match(request["request_id"]):
        raise Refused("a request with a valid request_id is required")
    if len(json.dumps(request)) > 100_000:
        raise Refused("request too large")
    status, alive = _chat_alive()
    if not alive or status.get("state") != "READY":
        return {"accepted": False, "reason": "NOT_READY", "state": (status or {}).get("state", "OFFLINE")}
    rid = request["request_id"]
    for name in (f"outbox/{rid}.jsonl", f"cancel/{rid}"):
        if os.path.exists(f"{CHAT_ROOT}/{name}"):
            os.remove(f"{CHAT_ROOT}/{name}")
    _write(f"{CHAT_ROOT}/inbox/{rid}.json", request)
    return {"accepted": True}


def chat_poll(params):
    rid, cursor = params.get("request_id"), params.get("cursor", 0)
    if not isinstance(rid, str) or not ID.match(rid) or not isinstance(cursor, int) or cursor < 0:
        raise Refused("bad poll")
    path = f"{CHAT_ROOT}/outbox/{rid}.jsonl"
    events, size, done = [], 0, False
    try:
        with open(path) as handle:
            for number, line in enumerate(handle):
                if number < cursor:
                    continue
                if not line.endswith("\n"):
                    break   # a partial line is read on the next poll
                size += len(line)
                if size > MAX_POLL_BYTES:
                    break
                event = json.loads(line)
                events.append(event)
                cursor = number + 1
                if event.get("done"):
                    done = True
                    break
    except FileNotFoundError:
        pass
    status, alive = _chat_alive()
    return {"events": events, "cursor": cursor, "done": done, "worker_alive": alive}


def chat_cancel(params):
    rid = params.get("request_id")
    if not isinstance(rid, str) or not ID.match(rid):
        raise Refused("bad request id")
    os.makedirs(f"{CHAT_ROOT}/cancel", exist_ok=True)
    open(f"{CHAT_ROOT}/cancel/{rid}", "w").close()
    return {"cancel_requested": True}


def chat_unload(params):
    status, alive = _chat_alive()
    if not alive:
        return {"unloading": False, "state": (status or {}).get("state", "OFFLINE")}
    open(f"{CHAT_ROOT}/unload", "w").close()
    return {"unloading": True}


def main(action, params):
    try:
        if action not in ACTIONS:
            raise Refused("unknown action")
        if not isinstance(params, dict):
            raise Refused("params must be an object")
        result = {"ok": True, "protocol": PROTOCOL, "result": globals()[action](params)}
    except Refused as error:
        result = {"ok": False, "protocol": PROTOCOL, "refused": str(error)[:200]}
    except Exception as error:   # never a traceback: it could carry paths
        result = {"ok": False, "protocol": PROTOCOL, "error": type(error).__name__}
    print("ATALLA_BRIDGE " + json.dumps(result), flush=True)
