"""A CPU stand-in for the persistent GPU session: the REAL DataApi/ModelApi/ObjectRef talk to an in-memory table store through ``_request``.
It computes real results (dedupe, filter, group-by sums) so tests can compare against an independent baseline. It is NOT a GPU and proves nothing about one."""
import threading

from atalla.session.client import AssistantApi, DataApi, ModelApi, ObjectRef

REGIONS = ["north", "south", "east", "west"]


def make_tables():
    raw = []
    for i in range(100):
        raw.append({"ticket_id": f"T{i:04d}", "created_at": f"2026-01-{1 + i % 5:02d}", "region": REGIONS[i % 4], "product": "p%d" % (i % 3), "category": ["billing", "bug", "how-to"][i % 3],
                    "revenue_cents": 90_000 + i * 3_000 + (2**53 if i == 7 else 0), "text": f"ticket {i} about {['billing', 'a bug', 'usage'][i % 3]}"})
    raw += [dict(r) for r in raw[:20]]                                     # 20 exact duplicates
    kb = [{"doc_id": f"D{i}", "category": "billing", "body": f"article {i} about charges and refunds"} for i in range(10)]
    regions = [{"region": r, "territory": f"T-{r}"} for r in REGIONS]
    return raw, kb, regions


class FakeGpu:
    def __init__(self, gate=None):
        self.tables: dict[str, list[dict]] = {}
        self.meta: dict[str, dict] = {}
        self.counter = 0
        self.model = {"model_id": "Qwen/Qwen3.5-27B-FP8", "pid": 1}
        self.model_loads, self.calls, self.timeline = 1, [], []
        self.gate, self.lock = gate, threading.Lock()
        self.session_id = "ses-test"
        raw, kb, regions = make_tables()
        seen = set()
        clean = [r for r in raw if not (tuple(r.items()) in seen or seen.add(tuple(r.items())))]
        for name, rows in (("sales_raw", raw), ("sales_clean", clean), ("kb", kb), ("regions_dim", regions)):
            self._add(name, rows, "frame")
        self.data, self.model_api, self.assistant = DataApi(self), ModelApi(self), AssistantApi(self)

    # the workflow runner reads these like a GpuSession
    @property
    def model_(self):
        return self.model_api

    def _add(self, name, rows, kind, info=None):
        self.counter += 1
        oid = f"h{self.counter}"
        version = 1 + sum(1 for m in self.meta.values() if m["name"] == name)
        self.tables[oid] = rows
        self.meta[oid] = {"id": oid, "name": name, "kind": kind, "version": version, "info": info or {}}
        return oid

    def _described(self, oid):
        m, rows = self.meta[oid], self.tables[oid]
        return {"id": oid, "name": m["name"], "kind": m["kind"], "rows": len(rows), "columns": {c: "x" for c in (rows[0] if rows else {})}, "bytes": 64 * len(rows) + 1,
                "version": m["version"], "lineage": [], "info": m["info"]}

    def objects(self):
        return [ObjectRef.of(self._described(o)) for o in self.meta]

    def status(self):
        return {"session_id": self.session_id, "state": "READY", "model_loads": self.model_loads, "model": self.model, "gpu": {"used_mib": 50000, "total_mib": 97887}}

    def _request(self, kind, body, **_):
        if kind == "model_unload":
            self.model = None
            self.timeline.append("unload")
            return {"unloaded": True}
        if kind == "generate":
            return {"text": "answer", "finish_reason": "stop", "tokens": None}
        assert kind == "data", kind
        method, p = body["method"], body["params"]
        if self.gate:
            self.gate(method)
        with self.lock:
            self.calls.append(method)
            self.timeline.append(method)
            return self._data(method, p)

    def _data(self, method, p):
        if method in ("sample", "profile", "search", "release", "predict"):
            return {"result": getattr(self, f"_{method}")(p)}
        oid = p["object"]
        rows = self.tables[oid]
        if method == "deduplicate":
            seen, out = set(), []
            for r in rows:
                key = tuple(r[c] for c in (p.get("subset") or r))
                if key not in seen:
                    seen.add(key); out.append(r)
            return {"object": self._described(self._add(p["name"], out, "frame"))}
        if method == "filter":
            ops = {"==": lambda a, b: a == b, ">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "!=": lambda a, b: a != b}
            if p["column"] not in (rows[0] if rows else {}):
                raise KeyError(p["column"])
            return {"object": self._described(self._add(p["name"], [r for r in rows if ops[p["op"]](r[p["column"]], p["value"])], "frame"))}
        if method == "aggregate":
            keys = [k.split(":")[0] for k in (p.get("group_by") or [])]
            groups: dict = {}
            for r in rows:
                groups.setdefault(tuple(r[k] for k in keys), []).append(r)
            out = []
            for key, members in groups.items():
                row = dict(zip(keys, key))
                for col, fns in (p.get("metrics") or {}).items():
                    for fn in fns:
                        vals = [m[col] for m in members]
                        row[f"{col}_{fn}"] = {"sum": lambda: sum(vals), "count": lambda: len(vals), "mean": lambda: sum(vals) / len(vals), "min": lambda: min(vals), "max": lambda: max(vals), "nunique": lambda: len(set(vals))}[fn]()
                out.append(row)
            out.sort(key=lambda r: [v for k, v in r.items() if k not in keys][0] if len(r) > len(keys) else 0, reverse=bool(p.get("descending", True)))
            oid2 = self._add(p["name"], out, "frame")
            return {"object": self._described(oid2), "rows": out[: p.get("limit", 200)]}
        if method == "train_classifier":
            return {"object": self._described(self._add(p["name"], [], "classifier", {"accuracy": 1.0, "baseline": 0.25}))}
        if method == "vector_index":
            return {"object": self._described(self._add(p["name"], rows, "index", {"dim": 8}))}
        raise AssertionError(method)

    def _sample(self, p):
        return {"rows": self.tables[p["object"]][: p["n"]], "redacted": True}

    def _profile(self, p):
        return {"rows": len(self.tables[p["object"]]), "duplicate_rows": len(self.tables[p["object"]]) - len({tuple(r.items()) for r in self.tables[p["object"]]})}

    def _search(self, p):
        return [{"doc_id": r["doc_id"], "score": 0.9} for r in self.tables[p["object"]][: p["top_k"]]]

    def _release(self, p):
        oid = p["object"]
        size = self._described(oid)["bytes"]
        self.tables.pop(oid); self.meta.pop(oid)
        return {"released": oid, "bytes": size}


class Session:
    """What the runner needs from a GpuSession."""
    def __init__(self, gpu: FakeGpu):
        self.gpu = gpu
        self.data = gpu.data
        self.model = gpu.model_api
        self.assistant = gpu.assistant

    def objects(self):
        return self.gpu.objects()

    def status(self):
        return self.gpu.status()
