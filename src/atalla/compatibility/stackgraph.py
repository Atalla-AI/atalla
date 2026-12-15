"""Typed dependency graph of one or more measured environments (pure, read-only, no network, nothing is installed or imported).

Input: environments as inventory snapshots (``distributions`` with ``name``, ``version`` and ``requires_dist``), optional declared components (native
binaries, Hugging Face model revisions, notebook sources, pipeline revisions, datasets) and optional intentional isolation (an environment that is
SUPPOSED to differ from the baseline, such as the RAPIDS worker environment).

Output (``atalla.stack-graph/1``): nodes with a kind and an identity, edges that are each evaluated against the versions of their own environment
(``satisfied`` / ``violated`` / ``missing`` / ``optional``), conflicts (violated edges only), cross-environment differences (listed as DIFFERENCES, never as
conflicts when both sides are declared isolated) and a component matrix. Nothing is inferred: a requirement whose marker cannot be evaluated is
``UNKNOWN``. The graph is evidence of the measured state, not a plan: installing anything still goes through the guarded planner.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from packaging.markers import InvalidMarker, UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

SCHEMA = "atalla.stack-graph/1"
KINDS = ("sdk", "marimo", "torch-stack", "cuda", "native", "vllm", "rapids", "model", "notebook", "pipeline", "dataset", "library")
RAPIDS = ("cudf", "cudf-cu13", "cudf-polars-cu13", "dask-cudf-cu13", "cuml", "cuml-cu13", "cugraph", "cugraph-cu13", "rmm", "rmm-cu13", "cuvs", "cuvs-cu13",
          "cupy-cuda13x", "pylibcudf-cu13", "libcudf-cu13", "libcuml-cu13", "libcugraph-cu13", "libcuvs-cu13", "librmm-cu13", "pylibraft-cu13",
          "libraft-cu13", "raft-dask-cu13", "pylibcugraph-cu13", "dask-cuda", "rapids-dask-dependency", "rapids-logger", "ucxx-cu13", "rapidsmpf-cu13")
TORCH = ("torch", "torchvision", "torchaudio", "triton", "torchcodec")


def canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def classify(name: str) -> str:
    n = canon(name)
    if n == "atalla-ai":
        return "sdk"
    if n == "marimo" or n.startswith("marimo-"):
        return "marimo"
    if n == "vllm":
        return "vllm"
    if n in RAPIDS or n in {canon(x) for x in RAPIDS}:
        return "rapids"
    if n in TORCH:
        return "torch-stack"
    if n.startswith(("nvidia-", "cuda-")) or n in ("cuda-toolkit", "cuda-bindings", "cuda-core", "cuda-pathfinder"):
        return "cuda"
    return "library"


def node_id(kind: str, name: str, version: str | None, env: str | None = None) -> str:
    return f"{kind}:{canon(name)}@{version or '-'}" + (f"#{env}" if env else "")


def _marker_env() -> dict[str, str]:
    return {"python_version": "3.13", "python_full_version": "3.13.0", "sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64",
            "os_name": "posix", "implementation_name": "cpython", "platform_python_implementation": "CPython", "extra": ""}


def evaluate(requirement: str, versions: dict[str, str]) -> dict[str, Any]:
    """Evaluate one Requires-Dist line against ``versions`` (canonical name -> version)."""
    try:
        req = Requirement(requirement)
    except InvalidRequirement:
        return {"name": requirement.split(";")[0].strip()[:80], "spec": "", "state": "UNKNOWN", "why": "unparsable requirement"}
    name, spec = canon(req.name), str(req.specifier)
    if req.marker is not None:
        if "extra" in str(req.marker):
            return {"name": name, "spec": spec, "state": "optional", "why": "extra"}
        try:
            applies = req.marker.evaluate(_marker_env())
        except (UndefinedComparison, UndefinedEnvironmentName, InvalidMarker):
            return {"name": name, "spec": spec, "state": "UNKNOWN", "why": "marker not evaluable"}
        if not applies:
            return {"name": name, "spec": spec, "state": "optional", "why": "marker is false here"}
    have = versions.get(name)
    if have is None:
        return {"name": name, "spec": spec, "state": "missing", "have": None}
    try:
        ok = req.specifier.contains(Version(have), prereleases=True)
    except InvalidVersion:
        return {"name": name, "spec": spec, "state": "UNKNOWN", "have": have, "why": "installed version is not PEP 440"}
    return {"name": name, "spec": spec, "state": "satisfied" if ok else "violated", "have": have}


def _versions(snapshot: dict) -> dict[str, str]:
    return {canon(d["name"]): d["version"] for d in snapshot.get("distributions", []) if d.get("name") and d.get("version")}


def build(environments: dict[str, dict], *, components: list[dict] | None = None, isolated: dict[str, str] | None = None) -> dict:
    """``environments``: id -> snapshot. ``isolated``: env id -> reason, for environments that are meant to differ (never reported as conflicts against each other)."""
    isolated = dict(isolated or {})
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    per_env: dict[str, dict[str, str]] = {}
    for env, snapshot in sorted(environments.items()):
        versions = _versions(snapshot)
        per_env[env] = versions
        for dist in snapshot.get("distributions", []):
            name, version = dist.get("name"), dist.get("version")
            if not name or not version:
                continue
            kind = classify(name)
            nid = node_id(kind, name, version, env)
            nodes[nid] = {"id": nid, "kind": kind, "name": canon(name), "version": version, "env": env,
                          "identity": {"record_sha256": dist.get("record_sha256"), "metadata_digest": dist.get("metadata_digest")}}
            for line in dist.get("requires_dist") or []:
                result = evaluate(line, versions)
                if result["state"] == "optional":
                    continue
                target_version = versions.get(result["name"])
                target = node_id(classify(result["name"]), result["name"], target_version, env) if target_version else None
                edges.append({"from": nid, "to": target, "env": env, "requires": result["name"], "spec": result["spec"], "state": result["state"],
                              **({"have": result["have"]} if result.get("have") else {})})
    for item in components or []:
        kind = item["kind"]
        if kind not in KINDS:
            raise ValueError(f"unknown component kind {kind!r}")
        nid = node_id(kind, item["name"], item.get("version") or item.get("revision"), item.get("env"))
        nodes[nid] = {"id": nid, "kind": kind, "name": item["name"], "version": item.get("version") or item.get("revision"), "env": item.get("env"),
                      "identity": {k: item[k] for k in ("sha256", "revision", "commit", "path") if k in item}, "status": item.get("status", "UNVERIFIED")}
        for line in item.get("requires") or []:
            env = item.get("env") or next(iter(per_env), None)
            result = evaluate(line, per_env.get(env, {}))
            if result["state"] == "optional":
                continue
            version = per_env.get(env, {}).get(result["name"])
            edges.append({"from": nid, "to": node_id(classify(result["name"]), result["name"], version, env) if version else None, "env": env,
                          "requires": result["name"], "spec": result["spec"], "state": result["state"], **({"have": result["have"]} if result.get("have") else {})})
    conflicts = sorted(({"env": e["env"], "from": e["from"], "requires": e["requires"], "spec": e["spec"], "have": e.get("have"), "state": e["state"]}
                        for e in edges if e["state"] in ("violated", "missing")), key=lambda c: (c["env"] or "", c["from"], c["requires"]))
    differences = []
    names = sorted({n for versions in per_env.values() for n in versions})
    for name in names:
        seen = {env: per_env[env][name] for env in per_env if name in per_env[env]}
        if len(set(seen.values())) > 1:
            both = [env for env in seen]
            intended = all(env in isolated for env in both[1:]) or any(env in isolated for env in both)
            differences.append({"name": name, "versions": seen, "classification": "INTENTIONAL_ISOLATION" if intended else "UNINTENDED_DIFFERENCE",
                                "reason": "; ".join(isolated[env] for env in both if env in isolated) or None})
    matrix = {kind: {env: sorted({f"{n['name']}=={n['version']}" for n in nodes.values() if n["kind"] == kind and n["env"] == env}) for env in sorted(per_env)}
              for kind in ("sdk", "marimo", "torch-stack", "cuda", "vllm", "rapids")}
    graph = {"schema": SCHEMA, "environments": {env: {"distributions": len(v), "isolated": isolated.get(env)} for env, v in sorted(per_env.items())},
             "nodes": [nodes[k] for k in sorted(nodes)], "edges": sorted(edges, key=lambda e: (e["env"] or "", e["from"], e["requires"])),
             "conflicts": conflicts, "differences": differences, "matrix": matrix,
             "summary": {"nodes": len(nodes), "edges": len(edges), "violated_or_missing": len(conflicts),
                         "unintended_differences": sum(1 for d in differences if d["classification"] == "UNINTENDED_DIFFERENCE"),
                         "unknown_edges": sum(1 for e in edges if e["state"] == "UNKNOWN")}}
    graph["fingerprint"] = hashlib.sha256(json.dumps({k: v for k, v in graph.items() if k != "fingerprint"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return graph


def changed_nodes(before: dict, after: dict) -> dict:
    """Monitoring: what moved between two graphs of the same environments (versions added, removed, changed; conflicts that appeared or were resolved)."""
    def index(graph):
        return {(n["env"], n["name"]): n["version"] for n in graph["nodes"] if n["kind"] not in ("model", "notebook", "pipeline", "dataset", "native")}
    a, b = index(before), index(after)
    key = lambda c: (c["env"], c["from"], c["requires"], c["spec"])  # noqa: E731
    ca, cb = {key(c) for c in before["conflicts"]}, {key(c) for c in after["conflicts"]}
    return {"added": sorted(f"{e}:{n}=={b[(e, n)]}" for (e, n) in b.keys() - a.keys()), "removed": sorted(f"{e}:{n}=={a[(e, n)]}" for (e, n) in a.keys() - b.keys()),
            "changed": sorted(f"{e}:{n} {a[(e, n)]} -> {b[(e, n)]}" for (e, n) in a.keys() & b.keys() if a[(e, n)] != b[(e, n)]),
            "new_conflicts": sorted(map(list, cb - ca)), "resolved_conflicts": sorted(map(list, ca - cb))}
