"""Python-owned workflow execution.

Studio's canvas edits a workflow; this module is the only thing that runs one. A workflow is the ``atalla.studio-workflow/1`` contract (see
``atalla.contracts``): nodes with typed ports, edges between ports. Every node maps to a typed method of the persistent GPU session
(``session.data.*``); there is no eval, no SQL string, no shell. The GPU data and model workers keep all compute.

* validation: unknown operations, missing required settings, ports that do not exist or do not match, inputs wired twice or not at all, cycles;
* execution: topological order, inputs resolved PORT BY PORT (never "the first upstream"), typed object handles, stop on the first failure;
* idempotent: the execution id is derived from the workflow and the caller's idempotency key, so a retried or duplicated start returns the same execution;
* cancellable between nodes (a running GPU call is not interrupted), bounded (one execution runs at a time, a short queue);
* tracked: each execution is an ``atalla`` run (online when the owner started it from Studio) with a step event per node and the SDK's own operation events;
* destructive operations need a plan and a one-use confirmation token bound to the exact objects, versions, model and session;
* narration: the Qwen step receives bounded measured evidence that names the run id and the object versions it came from.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from dataclasses import dataclass, field

from ..tracking.validation import canonical

SCHEMA = "atalla.studio-workflow/1"
EXECUTION_SCHEMA = "atalla.execution/1"
MAX_EVIDENCE_CHARS = 5000
MAX_QUEUE = 8
CONFIRMATION_TTL_S = 120
RELEASE_PREFIX = re.compile(r"^(wf|keep)_[a-z0-9_-]*$")
KEEP_NAME = re.compile(r"^keep_[a-z0-9_]{1,50}$")
COMPARE = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<=", "contains": "contains", "in": "in", "not_null": "notnull", "is_null": "isnull"}
AGGREGATE = {"n_unique": "nunique"}
DESTRUCTIVE = frozenset({"gpu_release", "qwen_unload"})
STATES = ("pending", "running", "done", "failed", "skipped", "cancelled")


class WorkflowError(Exception):
    """Refused before anything ran (invalid workflow, missing object, confirmation needed)."""

    def __init__(self, message: str, problems: list[str] | None = None, plan: dict | None = None):
        super().__init__(message)
        self.problems, self.plan = problems or [message], plan


@dataclass(frozen=True)
class OpSpec:
    inputs: tuple[tuple[str, bool], ...]    # (port name, required)
    outputs: tuple[str, ...]
    required: tuple[str, ...] = ()          # required params


# The operations a session can execute. The portable ones must match the registry's ports (a test compares them), so there is one source of truth.
OPS: dict[str, OpSpec] = {
    "load": OpSpec((), ("out",), ("dataset",)),
    "dedupe_exact": OpSpec((("in", True),), ("out",)),
    "filter": OpSpec((("in", True),), ("out",), ("column", "op")),
    "aggregate": OpSpec((("in", True),), ("out",), ("aggregations",)),
    "profile": OpSpec((("in", True),), ("out",)),
    "sample": OpSpec((("in", True),), ("out",)),
    "gpu_train_classifier": OpSpec((("in", True),), ("out",), ("text_column", "label_column")),
    "gpu_vector_index": OpSpec((("in", True),), ("out",), ("text_column",)),
    "gpu_search": OpSpec((("in", True),), ("out",), ("query",)),
    "qwen_narrate": OpSpec((("in", True),), (), ("instruction",)),
    "gpu_residency": OpSpec((("in", False),), ("out",)),
    "gpu_release": OpSpec((("in", False),), ("out",)),
    "qwen_unload": OpSpec((("in", False),), ()),
}


class _Nothing:
    """What a control step (status read, release, unload) passes on: the ordering edge is satisfied, but there is no table to use."""

    def __repr__(self) -> str:
        return "NOTHING"


NOTHING = _Nothing()
CONTROL = frozenset({"gpu_residency", "gpu_release", "qwen_unload"})


def _ref_view(ref) -> dict:
    return {"id": ref.id, "name": ref.name, "version": ref.version, "kind": ref.kind, "rows": ref.rows_count, "bytes": ref.bytes}


def order(workflow: dict) -> list[dict]:
    """Topological order, stable with respect to the order nodes are listed. Raises WorkflowError on a cycle."""
    incoming = {n["id"]: {e["source"] for e in workflow["edges"] if e["target"] == n["id"]} for n in workflow["nodes"]}
    done: set[str] = set()
    out: list[dict] = []
    while len(out) < len(workflow["nodes"]):
        step = next((n for n in workflow["nodes"] if n["id"] not in done and incoming[n["id"]] <= done), None)
        if step is None:
            raise WorkflowError("the workflow has a cycle")
        done.add(step["id"])
        out.append(step)
    return out


def validate(workflow: dict) -> list[str]:
    """Every reason this workflow cannot run, in plain words. Empty means it can."""
    problems: list[str] = []
    if not isinstance(workflow, dict) or workflow.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA}"]
    nodes, edges = workflow.get("nodes"), workflow.get("edges")
    if not isinstance(nodes, list) or not nodes or not isinstance(edges, list):
        return ["a workflow needs nodes and edges"]
    ids = [n.get("id") for n in nodes]
    if len(set(ids)) != len(ids):
        problems.append("node ids must be unique")
    by_id = {n.get("id"): n for n in nodes}
    for node in nodes:
        spec = OPS.get(node.get("op"))
        if spec is None:
            problems.append(f"{node.get('id')}: “{node.get('op')}” is not an operation this runtime can execute")
            continue
        params = node.get("params") or {}
        problems += [f"{node['id']}: {name} is required" for name in spec.required if params.get(name) in (None, "", [])]
        keep = params.get("keep_as")
        if keep not in (None, "") and not KEEP_NAME.match(str(keep)):
            problems.append(f"{node['id']}: keep_as must look like keep_<lowercase letters, digits, underscores>")
        if node["op"] == "gpu_release" and params.get("prefix") not in (None, "") and not RELEASE_PREFIX.match(str(params["prefix"])):
            problems.append(f"{node['id']}: a prefix may only start with wf_ or keep_")
    wired: dict[tuple[str, str], int] = {}
    for edge in edges:
        s, t = by_id.get(edge.get("source")), by_id.get(edge.get("target"))
        sp, tp = edge.get("source_port", "out"), edge.get("target_port", "in")
        if s is None or t is None:
            problems.append(f"edge {edge.get('source')}→{edge.get('target')} names a node that does not exist")
            continue
        sspec, tspec = OPS.get(s.get("op")), OPS.get(t.get("op"))
        if sspec and sp not in sspec.outputs:
            problems.append(f"{s['id']} ({s['op']}) has no output “{sp}”")
        if tspec and tp not in [p for p, _ in tspec.inputs]:
            problems.append(f"{t['id']} ({t['op']}) has no input “{tp}”")
        wired[(t["id"], tp)] = wired.get((t["id"], tp), 0) + 1
    problems += [f"{n}: input “{p}” is connected {c} times; an input takes exactly one edge" for (n, p), c in wired.items() if c > 1]
    for node in nodes:
        spec = OPS.get(node.get("op"))
        if spec:
            problems += [f"{node['id']}: required input “{port}” is not connected" for port, required in spec.inputs if required and (node["id"], port) not in wired]
    if not problems:
        try:
            order(workflow)
        except WorkflowError as error:
            problems.append(str(error))
    return problems


def fingerprint(workflow: dict) -> str:
    return hashlib.sha256(canonical({k: workflow[k] for k in ("id", "nodes", "edges")})).hexdigest()


@dataclass
class Execution:
    id: str
    run_id: str
    workflow: dict
    state: str = "queued"
    steps: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    narration: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    confirmed: dict | None = None      # the plan body the owner confirmed (object ids+versions, model, session); None for non-destructive workflows
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    def view(self) -> dict:
        """The ``atalla.execution/1`` contract plus the measured evidence references (never rows)."""
        return {"schema": EXECUTION_SCHEMA, "execution_id": self.id, "run_id": self.run_id, "workflow_id": self.workflow["id"], "state": self.state,
                "steps": [dict(s) for s in self.steps], "error": self.error, "objects": list(self.objects), "narration": self.narration,
                "evidence_items": len(self.evidence)}


class WorkflowRunner:
    """Runs workflows against a persistent GPU session (``GpuSession`` or a test double). One instance per process."""

    def __init__(self, session, clock=time.time):
        self.session, self.clock = session, clock
        self._executions: dict[str, Execution] = {}
        self._tokens: dict[str, dict] = {}
        self._saved_rows: dict[tuple[str, int], list] = {}   # (object id, version) -> the measured rows seen when it was built: exact evidence for a later reuse
        self._reuse: dict[str, str] = {}      # fingerprint of (operation, params, input id) -> object id, only valid while that object is still resident
        self._lock = threading.Lock()
        self._gpu = threading.Semaphore(1)    # one execution touches the GPU at a time
        self._queued = 0
        self._key_spec: dict[str, str] = {}   # idempotency key -> fingerprint of the workflow it first started

    # -- planning and confirmation ------------------------------------------------------------------------------------------
    def _targets(self, workflow: dict) -> tuple[list, bool]:
        objects, model = {}, False
        resident = list(self.session.objects())
        for node in workflow["nodes"]:
            p = node.get("params") or {}
            if node["op"] == "gpu_release":
                names, prefix = set(p.get("names") or []), p.get("prefix") or None
                for o in resident:
                    if o.name in names or (prefix is not None and o.name.startswith(prefix)):
                        objects[o.id] = o
            if node["op"] == "qwen_unload":
                model = True
        return sorted(objects.values(), key=lambda o: o.id), model

    def _body(self, workflow: dict) -> dict:
        status = self.session.status()
        objects, model = self._targets(workflow)
        return {"workflow": fingerprint(workflow), "session_id": status.get("session_id"), "model": (status.get("model") or {}).get("model_id") if model else None,
                "objects": [{"id": o.id, "name": o.name, "version": o.version} for o in objects]}

    def plan(self, workflow: dict) -> dict:
        """What a destructive workflow would free right now, plus a one-use token that confirms exactly this."""
        problems = validate(workflow)
        if problems:
            raise WorkflowError("invalid workflow", problems)
        body = self._body(workflow)
        digest = hashlib.sha256(canonical(body)).hexdigest()
        token = secrets.token_urlsafe(24)
        expires = self.clock() + CONFIRMATION_TTL_S
        with self._lock:
            self._tokens = {t: v for t, v in self._tokens.items() if v["expires"] > self.clock()}
            self._tokens[token] = {"digest": digest, "expires": expires, "body": body}
        return {"token": token, "digest": digest, "expires_at": expires, **body}

    def _confirm(self, workflow: dict, token: str | None) -> dict:
        fresh = self.plan(workflow)          # recomputed now: objects or the model may have changed since the owner looked
        if not token:
            raise WorkflowError("this workflow frees GPU memory and needs a confirmation of its plan", plan=fresh)
        with self._lock:
            held = self._tokens.pop(token, None)   # one use
            self._tokens.pop(fresh["token"], None)
        if not held or held["expires"] < self.clock():
            raise WorkflowError("the confirmation expired or was already used; review the plan again", plan=self.plan(workflow))
        if held["digest"] != fresh["digest"]:
            raise WorkflowError("what this workflow would free has changed since it was confirmed; review the plan again", plan=self.plan(workflow))
        return held["body"]   # the exact identities the owner saw: execution may only ever act on these

    # -- start, status, cancel ----------------------------------------------------------------------------------------------
    def start(self, workflow: dict, *, key: str | None = None, confirmation: str | None = None, track: str | None = None,
              narration: str = "prompt", reuse: str = "new_version", wait: bool = False) -> Execution:
        """Returns quickly with the execution handle. Starting the same workflow with the same key returns the same execution and runs nothing twice."""
        if narration not in ("prompt", "generate") or reuse not in ("new_version", "existing") or track not in (None, "offline", "online"):
            raise WorkflowError("narration, reuse or track has an unsupported value")
        problems = validate(workflow)
        if problems:
            raise WorkflowError("invalid workflow", problems)
        key = key or secrets.token_hex(8)
        with self._lock:
            first = self._key_spec.get(key)
        if first is not None and first != fingerprint(workflow):
            raise WorkflowError("this idempotency key was already used for a different workflow; use a new key")
        execution_id = hashlib.sha256(canonical({"w": fingerprint(workflow), "k": key})).hexdigest()[:16]
        with self._lock:
            existing = self._executions.get(execution_id)
            if existing:
                return existing
            if self._queued >= MAX_QUEUE:
                raise WorkflowError("too many workflows are waiting; try again when one finishes")
        confirmed = self._confirm(workflow, confirmation) if any(n["op"] in DESTRUCTIVE for n in workflow["nodes"]) else None
        have = {o.name for o in self.session.objects()}
        absent = [r["object"] for r in workflow.get("requires", []) if r["object"] not in have]
        if absent:
            raise WorkflowError("the GPU session has no object named " + ", ".join(f"“{a}”" for a in absent), [f"missing object “{a}”" for a in absent])
        execution = Execution(execution_id, execution_id, workflow, steps=[{"node": n["id"], "op": n["op"], "state": "pending"} for n in order(workflow)], confirmed=confirmed)
        with self._lock:
            # the decisive check and the binding are one step under the lock: two different specs racing on one unused key cannot both start
            bound = self._key_spec.get(key)
            if bound is not None and bound != fingerprint(workflow):
                raise WorkflowError("this idempotency key was already used for a different workflow; use a new key")
            winner = self._executions.setdefault(execution_id, execution)
            if winner is not execution:
                return winner
            self._key_spec[key] = fingerprint(workflow)       # a key is bound only by a start that really created an execution
            self._queued += 1
        thread = threading.Thread(target=self._run, args=(execution, track, narration, reuse), daemon=True, name=f"workflow-{execution_id}")
        thread.start()
        if wait:
            execution.done.wait()
        return execution

    def get(self, execution_id: str) -> Execution | None:
        return self._executions.get(execution_id)

    def status(self, execution_id: str) -> dict:
        execution = self.get(execution_id)
        if execution is None:
            raise LookupError("no such execution")
        return execution.view()

    def cancel(self, execution_id: str) -> dict:
        execution = self.get(execution_id)
        if execution is None:
            raise LookupError("no such execution")
        execution.cancel_flag.set()
        return execution.view()

    def list(self) -> list[dict]:
        return [e.view() for e in sorted(self._executions.values(), key=lambda e: e.created, reverse=True)[:50]]

    # -- the execution thread -----------------------------------------------------------------------------------------------
    def _run(self, execution: Execution, track: str | None, narration: str, reuse: str) -> None:
        run = None
        try:
            with self._gpu:
                with self._lock:
                    self._queued -= 1
                execution.state = "running"
                run = self._open_run(execution, track)
                self._execute(execution, run, narration, reuse)
        except Exception as error:     # a bug here must not leave the owner staring at "running"
            execution.state, execution.error = "failed", f"{type(error).__name__}: {str(error)[:300]}"
        finally:
            if run is not None:
                try:
                    run.finish("FINISHED" if execution.state == "succeeded" else "FAILED" if execution.state == "failed" else "INTERRUPTED")
                except Exception:
                    pass
            execution.done.set()

    def _open_run(self, execution: Execution, track: str | None):
        if track is None:
            return None
        from ..tracking import init

        return init("studio-workflows", id=execution.id, name=execution.workflow["title"][:200], mode=track, resume="allow",
                    config={"workflow": execution.workflow["id"], "fingerprint": fingerprint(execution.workflow)[:16]}, tags=["workflow"])

    def _step(self, execution: Execution, run, index: int, state: str, seconds: float = 0.0, detail: str = "", outputs: list | None = None) -> None:
        step = execution.steps[index]
        step.update(state=state, seconds=round(seconds, 4), detail=detail[:500], outputs=outputs or [])
        if run is not None and state in ("done", "failed", "cancelled", "skipped"):
            try:
                run._emit("step", {"node": step["node"], "op": step["op"], "state": state, "seconds": round(seconds, 4), "workflow": execution.workflow["id"]})
            except Exception:
                pass

    def _execute(self, execution: Execution, run, narration: str, reuse: str) -> None:
        workflow, data = execution.workflow, self.session.data
        handles: dict[str, object] = {}
        failed = False
        stale = self._stale(execution)
        if stale:   # the world changed while this waited in the queue: nothing destructive (or anything else) runs
            for index in range(len(execution.steps)):
                self._step(execution, run, index, "skipped", detail="the confirmed plan is stale")
            execution.state, execution.error = "failed", stale
            return
        for index, node in enumerate(order(workflow)):
            if execution.cancel_flag.is_set() or failed:
                self._step(execution, run, index, "cancelled" if execution.cancel_flag.is_set() else "skipped", detail="" if execution.cancel_flag.is_set() else "an earlier step failed")
                continue
            started = time.monotonic()
            self._step(execution, run, index, "running")
            try:
                outputs = self._node(execution, node, self._inputs(workflow, node, handles), data, narration, reuse)
                if outputs is not None:
                    handles[node["id"]] = outputs
                if outputs is not None and outputs is not NOTHING:
                    view = _ref_view(outputs)
                    if all(o["id"] != view["id"] for o in execution.objects):
                        execution.objects.append(view)
                self._step(execution, run, index, "done", time.monotonic() - started, self._detail(node, outputs), [_ref_view(outputs)] if outputs not in (None, NOTHING) else [])
            except Exception as error:
                failed = True
                execution.error = f"{node['id']}: {str(error)[:300]}"
                self._step(execution, run, index, "failed", time.monotonic() - started, str(error)[:300])
        if execution.cancel_flag.is_set():
            execution.state = "cancelled"
        else:
            execution.state = "failed" if failed else "succeeded"

    def _stale(self, execution: Execution) -> str | None:
        """Re-validate the confirmed plan under the GPU slot, immediately before anything runs. None means it still holds exactly."""
        plan = execution.confirmed
        if plan is None:
            return None
        now = self._body(execution.workflow)
        for field_name in ("session_id", "model", "objects"):
            if now[field_name] != plan[field_name]:
                return f"the confirmed plan is stale ({field_name} changed while the workflow waited); nothing was changed. Review a new plan and confirm again"
        return None

    @staticmethod
    def _detail(node: dict, ref) -> str:
        return f"{node['op']} → {ref.name} v{ref.version}" if ref not in (None, NOTHING) else node["op"]

    @staticmethod
    def _inputs(workflow: dict, node: dict, handles: dict) -> dict:
        """Port by port: the object wired to each declared input, or None for an optional input that is not connected."""
        found = {}
        for port, required in OPS[node["op"]].inputs:
            edge = next((e for e in workflow["edges"] if e["target"] == node["id"] and e.get("target_port", "in") == port), None)
            if edge is None:
                if required:
                    raise ValueError(f"input “{port}” is not connected")
                continue
            if edge["source"] not in handles:
                raise ValueError(f"nothing reached input “{port}”")
            found[port] = handles[edge["source"]]
        return found

    def _name(self, execution: Execution, node: dict, parent) -> tuple[str, bool]:
        keep = (node.get("params") or {}).get("keep_as") or None
        return (keep, True) if keep else (f"wf_{execution.workflow['id']}_{node['id']}"[:60], False)

    def _evidence(self, execution: Execution, node: dict, data) -> None:
        execution.evidence.append({"step": node["id"], "op": node["op"], "run_id": execution.run_id, "data": data})

    def _node(self, execution: Execution, node: dict, inputs: dict, data, narration: str, reuse: str):
        op, p = node["op"], node.get("params") or {}
        parent = inputs.get("in")
        if op not in CONTROL and op != "qwen_narrate" and parent is NOTHING:
            raise ValueError("no table reached this step (the step before it produces none)")
        name, kept = self._name(execution, node, parent)
        resident = {o.id: o for o in self.session.objects()}

        def cached(builder):
            """Reuse a kept result when the same operation on the same input object (same version) was already built and is still resident."""
            if reuse != "existing" or not kept or parent is None:
                return builder()
            key = hashlib.sha256(canonical({"op": op, "p": p, "in": parent.id, "v": parent.version, "name": name})).hexdigest()
            hit = self._reuse.get(key)
            if hit and hit in resident:
                return resident[hit]
            ref = builder()
            self._reuse[key] = ref.id
            return ref

        if op == "load":
            matches = sorted((o for o in resident.values() if o.name == p["dataset"]), key=lambda o: o.version)
            if not matches:
                raise ValueError(f"no resident object “{p['dataset']}”")
            return matches[-1]
        if op == "dedupe_exact":
            return cached(lambda: data.deduplicate(parent, subset=p.get("columns"), name=name))
        if op == "filter":
            if p["op"] not in COMPARE:
                raise ValueError(f"unsupported comparison {p['op']}")
            return cached(lambda: data.filter(parent, column=p["column"], op=COMPARE[p["op"]], value=p.get("value"), name=name))
        if op == "aggregate":
            metrics: dict[str, list] = {}
            for a in p["aggregations"]:
                if not a.get("column"):
                    raise ValueError("every aggregation here needs a column")
                metrics.setdefault(a["column"], []).append(AGGREGATE.get(a["function"], a["function"]))
            ref = cached(lambda: data.aggregate(parent, group_by=p.get("group_by") or [], metrics=metrics, sort_by=p.get("sort_by"), name=name))
            rows, source = list(ref.rows)[:50], "built"
            if rows:
                self._saved_rows[(ref.id, ref.version)] = rows
            elif ref.rows_count == 0:
                source = "empty"                                     # a legitimately empty result is evidence too
            elif (ref.id, ref.version) in self._saved_rows:
                rows, source = self._saved_rows[(ref.id, ref.version)], "saved"          # the same object and version measured earlier by this runner
            else:
                source = "none"                                      # evidence is absent (not an empty result): say so, never present it as measured
            self._evidence(execution, node, {"object": _ref_view(ref), "rows": rows, "rows_source": source, "rows_complete": len(rows) >= ref.rows_count or source == "empty"})
            return ref
        if op == "profile":
            self._evidence(execution, node, {"object": _ref_view(parent), "profile": data.profile(parent)})
            return parent
        if op == "sample":
            self._evidence(execution, node, {"object": _ref_view(parent), "sample": data.sample(parent, n=min(int(p.get("n", 5)), 20))})
            return parent
        if op == "gpu_train_classifier":
            ref = cached(lambda: data.train_classifier(parent, p["text_column"], p["label_column"], name=name))
            self._evidence(execution, node, {"object": _ref_view(ref), "info": ref.info})
            return ref
        if op == "gpu_vector_index":
            ref = cached(lambda: data.vector_index(parent, p["text_column"], name=name))
            self._evidence(execution, node, {"object": _ref_view(ref), "info": ref.info})
            return ref
        if op == "gpu_search":
            self._evidence(execution, node, {"object": _ref_view(parent), "hits": data.search(parent, str(p["query"]), top_k=min(int(p.get("top_k", 3)), 10))})
            return parent
        if op == "gpu_residency":
            status = self.session.status()
            gpu = status.get("gpu") or {}
            self._evidence(execution, node, {"session_id": status.get("session_id"), "state": status.get("state"), "model": (status.get("model") or {}).get("model_id"),
                                             "model_loads": status.get("model_loads"), "gpu_used_mib": gpu.get("used_mib"), "gpu_total_mib": gpu.get("total_mib"),
                                             "objects": [{"name": o.name, "kind": o.kind, "bytes": o.bytes, "version": o.version} for o in list(resident.values())[:40]],
                                             "objects_total": len(resident)})
            return parent if parent not in (None,) and parent is not NOTHING else NOTHING
        if op == "gpu_release":
            names, prefix = set(p.get("names") or []), p.get("prefix") or None
            allowed = {(t["id"], t["version"]) for t in (execution.confirmed or {}).get("objects", [])}   # only identities the owner confirmed
            hit = [o for o in resident.values() if (o.id, o.version) in allowed and (o.name in names or (prefix is not None and o.name.startswith(prefix)))]
            freed = 0
            for o in hit:
                freed += int((data.release(o.id) or {}).get("bytes") or o.bytes or 0)
            self._evidence(execution, node, {"released": [{"name": o.name, "version": o.version} for o in hit], "bytes": freed})
            return NOTHING
        if op == "qwen_unload":
            model = (self.session.status().get("model") or {}).get("model_id")
            if model and model != (execution.confirmed or {}).get("model"):
                raise WorkflowError("the resident model is not the one that was confirmed; nothing was unloaded")
            if model:
                self.session.model.unload()
                self._evidence(execution, node, {"unloaded": model})
            return None
        if op == "qwen_narrate":
            prompt = self.narration_prompt(execution, str(p["instruction"]))
            execution.narration = {"prompt": prompt, "run_id": execution.run_id, "objects": list(execution.objects), "evidence_items": len(execution.evidence), "answer": None}
            if narration == "generate":
                reply = self.session.model.generate(prompt, max_tokens=400)
                execution.narration["answer"] = {"text": reply.get("text"), "finish": reply.get("finish_reason"), "tokens": reply.get("tokens")}
            return None
        raise ValueError(f"{op} has no typed GPU method")

    def narration_prompt(self, execution: Execution, instruction: str) -> str:
        """Bounded, structured, measured evidence. It names the run and the object versions so the chat answer, the charts and the run record agree."""
        evidence = json.dumps(execution.evidence, default=str, separators=(",", ":"))
        if len(evidence) > MAX_EVIDENCE_CHARS:
            evidence = evidence[:MAX_EVIDENCE_CHARS] + "…(truncated)"
        objects = ", ".join(f"{o['name']} v{o['version']}" for o in execution.objects) or "none"
        return (f"Workflow “{execution.workflow['title']}” (run {execution.run_id}). {instruction}\n\nUse only the measured evidence below. Quote numbers exactly and say if "
                f"something is not in the evidence.\n\nObjects measured: {objects}\n\nEvidence:\n{evidence}")
