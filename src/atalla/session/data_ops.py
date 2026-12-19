"""Typed operations on GPU-resident objects. Runs inside the data worker; the objects never leave it.

``frames`` is the dataframe module: cuDF on the GPU, pandas only in CPU tests (which report backend ``pandas``, never a GPU result).
Every argument is checked against the object's real schema before anything is computed; results handed back are small and bounded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .protocol import SessionError

AGGREGATIONS = ("sum", "mean", "min", "max", "count", "nunique")
COMPARISONS = ("==", "!=", ">", ">=", "<", "<=", "in", "contains", "isnull", "notnull")
MAX_ROWS = 200
MISSING = "(missing)"
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


@dataclass
class Entry:
    id: str
    name: str
    kind: str                      # frame | classifier | index
    value: object
    version: int = 1
    lineage: list = field(default_factory=list)     # [{"op":..., "parents":[...], "args":{...}}]
    bytes: int = 0
    rows: int = 0
    columns: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    used: float = field(default_factory=time.time)

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind, "version": self.version, "rows": self.rows, "columns": self.columns,
                "bytes": self.bytes, "lineage": self.lineage, "info": self.info, "created": self.created, "used": self.used,
                "residency": "gpu"}


class Store:
    def __init__(self, frames, generation: int, roots: list[str], gpu: bool):
        self.frames, self.generation, self.gpu = frames, generation, gpu
        self.roots = [Path(root).resolve() for root in roots]
        self.objects: dict[str, Entry] = {}
        self.reads = 0                  # file reads since this worker started: unchanged between turns proves residency
        self._sequence = 0

    # -- registry ---------------------------------------------------------------------------------------------------------------------
    def get(self, identifier, kind: str = "frame") -> Entry:
        entry = self.objects.get(str(identifier))
        if entry is None:
            raise SessionError("STALE_HANDLE", f"no live object {identifier!r} in this worker (released or from an earlier worker)")
        if entry.kind != kind:
            raise SessionError("BAD_REQUEST", f"{identifier} is a {entry.kind}, not a {kind}")
        entry.used = time.time()
        return entry

    def add(self, value, name: str, kind: str = "frame", lineage: list | None = None, info: dict | None = None, size: int = 0) -> Entry:
        self._sequence += 1
        entry = Entry(f"d{self.generation}-{self._sequence}", name, kind, value, lineage=lineage or [], info=info or {})
        if kind == "frame":
            entry.rows = int(len(value))
            entry.columns = {str(c): self._describe_type(value, c, t) for c, t in value.dtypes.items()}
            entry.bytes = int(value.memory_usage(deep=True).sum())
        else:
            entry.bytes = size
        self.objects[entry.id] = entry
        return entry

    def _describe_type(self, frame, column, dtype) -> str:
        """The dtype, with a note when a text column holds ISO timestamps: grouping it raw would give one group per instant, not per day."""
        kind = str(dtype)
        if kind in ("object", "str", "string"):
            head = [v for v in self.rows(frame[[column]], 20) if v.get(str(column))]
            if head and all(TIMESTAMP.match(str(v[str(column)])) for v in head):
                return f"{kind} (ISO timestamp; per day group by {column}:day, per month {column}:month)"
        return kind

    def list(self) -> list[dict]:
        return [entry.describe() for entry in self.objects.values()]

    def used_mib(self) -> int:
        return sum(entry.bytes for entry in self.objects.values()) // 2**20

    def release(self, object) -> dict:
        entry = self.objects.pop(str(object), None)
        if entry is None:
            raise SessionError("STALE_HANDLE", f"no live object {object!r}")
        return {"released": entry.id, "bytes": entry.bytes}

    # -- helpers ----------------------------------------------------------------------------------------------------------------------
    def _path(self, path) -> Path:
        resolved = Path(str(path)).resolve()
        if not any(resolved == root or root in resolved.parents for root in self.roots):
            raise SessionError("BAD_REQUEST", "the path is outside the session's data folders")
        return resolved

    @staticmethod
    def column(entry: Entry, name) -> str:
        if name not in entry.columns:
            raise SessionError("BAD_REQUEST", f"{entry.name} has no column {name!r}; columns: {', '.join(entry.columns)}")
        return name

    def _is_text(self, series) -> bool:
        return str(series.dtype) in ("object", "str", "string")

    def rows(self, frame, limit: int = MAX_ROWS) -> list[dict]:
        head = frame.head(limit)
        head = head.to_pandas() if hasattr(head, "to_pandas") else head
        return json.loads(head.to_json(orient="records", date_format="iso"))

    # -- loading ----------------------------------------------------------------------------------------------------------------------
    def estimate_load_mib(self, path) -> int:
        file = self._path(path)
        if not file.is_file():
            raise SessionError("BAD_REQUEST", f"no file at {file}")
        factor = {".parquet": 8, ".csv": 3, ".jsonl": 3}.get(file.suffix.lower())
        if factor is None:
            raise SessionError("BAD_REQUEST", "load supports .parquet, .csv and .jsonl")
        return max(1, file.stat().st_size * factor // 2**20)

    def load(self, path, name: str | None = None) -> Entry:
        file = self._path(path)
        self.estimate_load_mib(file)
        suffix = file.suffix.lower()
        if suffix == ".parquet":
            frame = self.frames.read_parquet(str(file))
        elif suffix == ".csv":
            frame = self.frames.read_csv(str(file))
        else:
            frame = self.frames.read_json(str(file), lines=True)
        self.reads += 1
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        return self.add(frame, name or file.stem, lineage=[{"op": "load", "parents": [], "args": {"file": file.name, "sha256": digest}}])

    # -- transforms: each returns a NEW object, the source is never changed -----------------------------------------------------------
    def deduplicate(self, object, subset: list | None = None, name: str | None = None) -> Entry:
        entry = self.get(object)
        subset = [self.column(entry, c) for c in subset] if subset else None
        clean = entry.value.drop_duplicates(subset=subset)
        made = self.add(clean, name or f"{entry.name}_clean",
                        lineage=[*entry.lineage, {"op": "deduplicate", "parents": [entry.id], "args": {"subset": subset}}])
        made.info = {"removed": entry.rows - made.rows}
        return made

    def filter(self, object, column: str, op: str, value=None, name: str | None = None) -> Entry:
        entry = self.get(object)
        series = entry.value[self.column(entry, column)]
        if op not in COMPARISONS:
            raise SessionError("BAD_REQUEST", f"comparison must be one of {', '.join(COMPARISONS)}")
        if op in ("isnull", "notnull"):
            missing = series.isnull()
            if self._is_text(series):
                missing = missing | (series.fillna("") == "")
            mask = missing if op == "isnull" else ~missing
        elif op == "contains":
            mask = series.astype("str").str.contains(re.escape(str(value)))
        else:
            if str(series.dtype).startswith(("int", "uint", "float")):
                try:
                    cast = [float(v) for v in value] if op == "in" else float(value)
                except (TypeError, ValueError):
                    raise SessionError("BAD_REQUEST", f"{column} is numeric; {value!r} is not a number") from None
            else:
                cast = [str(v) for v in value] if op == "in" else str(value)
            if op == "in":
                mask = series.isin(cast)
            else:
                mask = {"==": series == cast, "!=": series != cast, ">": series > cast, ">=": series >= cast, "<": series < cast,
                        "<=": series <= cast}[op]
        return self.add(entry.value[mask.fillna(False)], name or f"{entry.name}_filtered",
                        lineage=[*entry.lineage, {"op": "filter", "parents": [entry.id], "args": {"column": column, "op": op, "value": value}}])

    def _group_key(self, entry: Entry, spec: str):
        column, _, part = str(spec).partition(":")
        series = entry.value[self.column(entry, column)]
        if part:
            if part not in ("day", "month"):
                raise SessionError("BAD_REQUEST", "a date part is :day or :month")
            return f"{column}_{part}", series.astype("str").str.slice(0, 10 if part == "day" else 7)
        if self._is_text(series):
            series = series.fillna("").replace("", MISSING)
        return column, series

    def aggregate(self, object, group_by: list | None = None, metrics: dict | None = None, sort_by: str | None = None,
                  descending: bool = True, limit: int = MAX_ROWS, name: str | None = None) -> tuple[Entry, list[dict]]:
        entry = self.get(object)
        if not metrics:
            raise SessionError("BAD_REQUEST", 'metrics is required, for example {"revenue_cents": "sum"}')
        named, data = [], {}
        keys = []
        for spec in group_by or []:
            label, series = self._group_key(entry, spec)
            data[label] = series
            keys.append(label)
        for column, functions in metrics.items():
            self.column(entry, column)
            for function in [functions] if isinstance(functions, str) else functions:
                if function not in AGGREGATIONS:
                    raise SessionError("BAD_REQUEST", f"aggregation must be one of {', '.join(AGGREGATIONS)}")
                if function in ("sum", "mean") and self._is_text(entry.value[column]):
                    raise SessionError("BAD_REQUEST", f"{function} needs a numeric column; {column} is text")
                named.append((column, function, f"{column}_{function}"))
                data[f"{column}__value"] = entry.value[column]
        work = self.frames.DataFrame(data)
        if keys:
            grouped = work.groupby(keys, dropna=False).agg(**{out: (f"{c}__value", f) for c, f, out in named}).reset_index()
        else:
            grouped = self.frames.DataFrame({out: [getattr(work[f"{c}__value"], f)()] for c, f, out in named})
        order = sort_by or (named[0][2] if keys else None)
        if order:
            if order not in grouped.columns:
                raise SessionError("BAD_REQUEST", f"sort_by must be one of {', '.join(map(str, grouped.columns))}")
            # ties are broken by the group keys, so the same question gives the same order every time
            grouped = grouped.sort_values([order, *[k for k in keys if k != order]], ascending=[not descending] + [True] * len([k for k in keys if k != order]))
        limit = max(1, min(int(limit), MAX_ROWS))
        made = self.add(grouped.reset_index(drop=True), name or f"{entry.name}_by_{'_'.join(keys) or 'all'}",
                        lineage=[*entry.lineage, {"op": "aggregate", "parents": [entry.id],
                                                  "args": {"group_by": group_by or [], "metrics": metrics, "descending": bool(descending)}}])
        return made, self.rows(made.value, limit)

    def join(self, left, right, on: str, how: str = "inner", name: str | None = None) -> Entry:
        a, b = self.get(left), self.get(right)
        if how not in ("inner", "left"):
            raise SessionError("BAD_REQUEST", "how must be inner or left")
        self.column(a, on), self.column(b, on)
        return self.add(a.value.merge(b.value, on=on, how=how), name or f"{a.name}_{b.name}",
                        lineage=[*a.lineage, {"op": "join", "parents": [a.id, b.id], "args": {"on": on, "how": how}}])

    def estimate_join_mib(self, left, right, on: str) -> int:
        """Size of the joined result from the key counts, computed before any join runs: a many-to-many key can multiply rows."""
        a, b = self.get(left), self.get(right)

        def counts(entry, label):
            keys = self.frames.DataFrame({"k": entry.value[self.column(entry, on)], label: 1})
            return keys.groupby("k", dropna=False).agg(**{label: (label, "sum")}).reset_index()   # null keys match each other in a join

        matched = counts(a, "l").merge(counts(b, "r"), on="k")
        rows = int((matched["l"].astype("int64") * matched["r"].astype("int64")).sum()) if len(matched) else 0
        row_bytes = a.bytes / max(a.rows, 1) + b.bytes / max(b.rows, 1)
        return int(max(rows, a.rows) * row_bytes * 2) // 2**20 + 1      # x2: working space beside the result

    # -- reading: bounded, small ------------------------------------------------------------------------------------------------------
    def profile(self, object) -> dict:
        entry = self.get(object)
        columns = {}
        for name, dtype in entry.columns.items():
            series = entry.value[name]
            missing = series.isnull()
            if self._is_text(series):
                missing = missing | (series.fillna("") == "")
            info = {"type": dtype, "missing": int(missing.sum()), "distinct": int(series.nunique())}
            if dtype.startswith(("int", "uint", "float")):
                info.update(min=float(series.min()), max=float(series.max()), sum=float(series.sum()))
            columns[name] = info
        return {"object": entry.id, "version": entry.version, "rows": entry.rows,
                "duplicate_rows": entry.rows - int(len(entry.value.drop_duplicates())), "columns": columns}

    def sample(self, object, n: int = 5) -> dict:
        from ..security.redaction import Redactor

        entry = self.get(object)
        rows = self.rows(entry.value, max(1, min(int(n), 20)))
        redactor = Redactor("mask")
        for row in rows:
            for key, value in row.items():
                if isinstance(value, str):
                    row[key] = redactor.redact(value)[:300]
        return {"object": entry.id, "version": entry.version, "rows": rows, "note": "first rows, personal data patterns redacted"}

    # -- models and indexes (GPU only) ------------------------------------------------------------------------------------------------
    def _ml(self):
        if not self.gpu:
            raise SessionError("NOT_READY", "classifiers and vector indexes need the RAPIDS GPU worker")
        import cupy
        from cuml.feature_extraction.text import TfidfVectorizer

        return cupy, TfidfVectorizer

    def train_classifier(self, object, text_column: str, label_column: str, test_fraction: float = 0.2, name: str | None = None) -> Entry:
        cupy, vectorizer_type = self._ml()
        from cuml.linear_model import LogisticRegression

        entry = self.get(object)
        self.column(entry, text_column), self.column(entry, label_column)
        frame = entry.value[entry.value[text_column].fillna("") != ""]
        frame = frame.sort_values(list(frame.columns)).reset_index(drop=True)
        labels = frame[label_column].astype("category")
        codes = labels.cat.codes.astype("int32")
        classes = labels.cat.categories.to_arrow().to_pylist()
        vectorizer = vectorizer_type()
        matrix = vectorizer.fit_transform(frame[text_column]).toarray().astype("float32")
        split = int(len(frame) * (1 - min(max(float(test_fraction), 0.05), 0.5)))
        order = cupy.random.RandomState(42).permutation(len(frame))
        train, test = order[:split], order[split:]
        truth = cupy.asarray(codes.values)
        model = LogisticRegression().fit(matrix[train], truth[train])
        predicted = cupy.asarray(getattr(model.predict(matrix[test]), "values", model.predict(matrix[test])))
        counts = cupy.bincount(truth[train])
        info = {"text_column": text_column, "label_column": label_column, "train_rows": split, "test_rows": len(frame) - split,
                "classes": classes, "test_accuracy": round(float((predicted == truth[test]).mean()), 4),
                "majority_baseline": round(float((truth[test] == counts.argmax()).mean()), 4)}
        cupy.cuda.runtime.deviceSynchronize()
        return self.add((vectorizer, model, classes), name or f"{entry.name}_classifier", "classifier",
                        [*entry.lineage, {"op": "train_classifier", "parents": [entry.id],
                                          "args": {"text_column": text_column, "label_column": label_column, "test_fraction": test_fraction}}],
                        info, size=int(matrix.shape[1]) * len(classes) * 4)

    def predict(self, object, texts: list) -> dict:
        cupy, _ = self._ml()
        entry = self.get(object, "classifier")
        vectorizer, model, classes = entry.value
        if not isinstance(texts, list) or not 1 <= len(texts) <= 50:
            raise SessionError("BAD_REQUEST", "predict takes 1 to 50 texts")
        matrix = vectorizer.transform(self.frames.Series([str(t)[:2000] for t in texts])).toarray().astype("float32")
        codes = model.predict(matrix)
        codes = cupy.asnumpy(cupy.asarray(getattr(codes, "values", codes)))
        return {"object": entry.id, "labels": [classes[int(c)] for c in codes]}

    def vector_index(self, object, text_column: str, name: str | None = None) -> Entry:
        cupy, vectorizer_type = self._ml()
        from cuvs.neighbors import brute_force

        entry = self.get(object)
        self.column(entry, text_column)
        vectorizer = vectorizer_type()
        base = vectorizer.fit_transform(entry.value[text_column].fillna("")).toarray().astype("float32")
        index = brute_force.build(base, metric="sqeuclidean")
        cupy.cuda.runtime.deviceSynchronize()
        # the index keeps its own reference to the vectors and rows, so releasing the source frame does not invalidate it
        return self.add((vectorizer, index, base, entry.value), name or f"{entry.name}_index", "index",
                        [*entry.lineage, {"op": "vector_index", "parents": [entry.id], "args": {"text_column": text_column}}],
                        {"vectors": int(base.shape[0]), "dimensions": int(base.shape[1]), "method": "TF-IDF + cuVS exact search"},
                        size=int(base.nbytes))

    def search(self, object, query: str, top_k: int = 3) -> dict:
        cupy, _ = self._ml()
        from cuvs.neighbors import brute_force

        entry = self.get(object, "index")
        vectorizer, index, base, frame = entry.value
        asked = vectorizer.transform(self.frames.Series([str(query)[:2000]])).toarray().astype("float32")
        k = max(1, min(int(top_k), 10, int(base.shape[0])))
        distances, neighbors = brute_force.search(index, asked, k)
        neighbors = [int(i) for i in cupy.asnumpy(cupy.asarray(neighbors))[0]]
        rows = self.rows(frame.iloc[neighbors], k)
        for row, distance in zip(rows, cupy.asnumpy(cupy.asarray(distances))[0]):
            row["distance"] = round(float(distance), 4)
        return {"object": entry.id, "query": str(query)[:200], "hits": rows}

    # -- checkpoint -------------------------------------------------------------------------------------------------------------------
    def checkpoint(self, folder) -> dict:
        """Frames are written as Parquet; classifiers and indexes are recorded as the recipe that rebuilds them."""
        target = self._path(folder)
        target.mkdir(parents=True, exist_ok=True)
        records = []
        for entry in self.objects.values():
            record = {k: v for k, v in entry.describe().items() if k in ("id", "name", "kind", "lineage", "rows", "columns")}
            if entry.kind == "frame":
                file = target / f"{entry.id}.parquet"
                entry.value.to_parquet(str(file))
                record.update(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            records.append(record)
        temporary = target / "checkpoint.tmp"
        temporary.write_text(json.dumps({"schema": "atalla.checkpoint/1", "objects": records}, indent=1, default=str))
        os.replace(temporary, target / "checkpoint.json")
        return {"folder": str(target), "objects": len(records)}

    def restore(self, folder) -> dict:
        """New objects with NEW ids. Every file is checked against its recorded hash first."""
        source = self._path(folder)
        try:
            manifest = json.loads((source / "checkpoint.json").read_text())
            records = manifest["objects"]
        except (OSError, ValueError, KeyError):
            raise SessionError("BAD_REQUEST", "no readable checkpoint in that folder") from None
        for record in records:
            if record["kind"] == "frame" and hashlib.sha256((source / Path(record["file"]).name).read_bytes()).hexdigest() != record["sha256"]:
                raise SessionError("FAILED", f"checkpoint file for {record['name']} does not match its hash; nothing was restored")
        mapping = {}
        for record in [r for r in records if r["kind"] == "frame"]:
            frame = self.frames.read_parquet(str(source / Path(record["file"]).name))
            self.reads += 1
            mapping[record["id"]] = self.add(frame, record["name"], lineage=record["lineage"]).id
        skipped = []
        for record in [r for r in records if r["kind"] != "frame"]:
            step = record["lineage"][-1]
            parent = mapping.get(step["parents"][0])
            if parent is None:
                skipped.append(record["name"])
                continue
            build = self.train_classifier if step["op"] == "train_classifier" else self.vector_index
            mapping[record["id"]] = build(parent, name=record["name"], **step["args"]).id
        return {"restored": mapping, "skipped": skipped}
