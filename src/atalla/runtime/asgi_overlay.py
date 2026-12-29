"""Build a clean, isolated ASGI overlay for the Atalla Studio relay. Pure standard library; run it with the notebook's Python 3.13.

    python -m atalla.runtime.asgi_overlay TARGET_DIR [EXTRA_PYTHONPATH]

Only needed when `pip install "atalla-ai[studio]"` into the notebook's own environment is not possible.

The overlay holds ONLY the packages the base environment does not have (fastapi and its pure-Python friends). It never contains pydantic,
pydantic-core, anyio, uvicorn or cryptography: the base environment's compiled copies stay in charge, so a shadowing copy with a missing native
extension (pydantic_core._pydantic_core) cannot happen again. Existing folders are moved aside, never deleted.
"""
import importlib
import json
import os
import subprocess
import sys
import time

CORE = ["fastapi>=0.115,<1", "starlette", "annotated-doc", "typing-inspection", "typing-extensions"]
PROBE = "import sys, json\nfor m in ('pydantic','pydantic_core._pydantic_core','fastapi','uvicorn','anyio','cryptography'):\n    __import__(m)\nimport pydantic\nclass P(pydantic.BaseModel):\n    n:int\nassert P(n='3').n==3\nprint('ok', pydantic.VERSION)\n"


def probe(target: str, extra_path: str = "") -> tuple[bool, str, str | None]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (target, extra_path) if p))
    done = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, env=env, cwd="/tmp")
    if done.returncode == 0:
        return True, done.stdout.strip(), None
    last = (done.stderr.strip().splitlines() or ["?"])[-1]
    missing = last.split("'")[1] if "No module named" in last and "'" in last else None
    return False, last, missing


def build(target: str, extra_path: str = "") -> int:
    if os.path.isdir(target) and os.listdir(target):
        aside = f"{target}.aside-{int(time.time())}"
        os.rename(target, aside)
        print("moved the previous overlay aside:", aside)
    os.makedirs(target)
    install = lambda *pkgs: subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", target, *pkgs],
                                           capture_output=True, text=True)
    done = install(*CORE)
    if done.returncode:
        print("pip failed:", done.stderr[-600:]); return 2
    for _ in range(10):   # a missing pure-Python dependency is named by the probe: add exactly that one
        ok, line, missing = probe(target, extra_path)
        if ok:
            print(json.dumps({"overlay": target, "probe": line, "packages": sorted(n for n in os.listdir(target) if n.endswith(".dist-info"))}))
            return 0
        if not missing or missing.split(".")[0] in ("pydantic", "pydantic_core", "anyio", "uvicorn", "cryptography"):
            print("not repairable by adding pure-Python packages:", line); return 3
        top = missing.split(".")[0].replace("_", "-")
        print("adding", top)
        if install(top).returncode:
            print("could not install", top); return 4
    print("gave up"); return 5


if __name__ == "__main__":
    raise SystemExit(build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""))
