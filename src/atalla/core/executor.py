"""Run a validated pipeline on the CPU (or explicitly selected GPU) backend."""

import json
import os
import secrets
import time
from pathlib import Path

import polars as pl

from ..ai import preparation, similarity, tokenization
from ..artifacts.manifest import describe, now, sha256_file, write_manifest
from ..datasets import ingestion, profiling
from ..engines import cudf, duckdb_sql, rapids
from ..engines.selection import Selector
from ..exceptions import EngineUnavailableError, ExecutionError, PipelineValidationError
from ..quality import checks, report as reporting
from ..security import redaction
from ..security.paths import resolve_within
from ..transforms import tabular
from ..transforms.tabular import ROW_ID
from . import graph
from .registry import OPERATIONS
from .schemas import PipelineSpec


def _public(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.drop(ROW_ID, strict=False)


def _number(frame: pl.DataFrame) -> pl.DataFrame:
    return _public(frame).with_row_index(ROW_ID).with_columns(pl.col(ROW_ID).cast(pl.Int64))


class _Run:
    def __init__(self, spec: PipelineSpec, workspace: Path):
        self.spec, self.workspace = spec, workspace
        self.run_id = f"{now()[:19].replace(':', '').replace('-', '')}-{secrets.token_hex(3)}"
        self.directory = resolve_within(workspace, f"runs/{self.run_id}")
        self.directory.mkdir(parents=True)
        self.selector = Selector(spec.engine.preference, spec.engine.allow_cpu_fallback)
        self.frames: dict[str, pl.DataFrame] = {}
        self.rejected: list[dict] = []
        self.review: list[dict] = []
        self.metrics: list[dict] = []
        self.artifacts: list[dict] = []
        self.sources: list[dict] = []
        self.warnings: list[str] = []
        self.profiles: dict[str, dict] = {}
        self.pii: dict[str, int] = {}
        self.split_policy: dict | None = None
        self.token_column: str | None = None

    def reject(self, node, rows: pl.DataFrame, reason: str):
        ids = rows[ROW_ID].to_list() if ROW_ID in rows.columns else [None] * rows.height
        self.rejected += [
            {"row_id": i, "node_id": node.id, "op": node.op, "reason": reason} for i in ids
        ]

    def count_pii(self, frame, columns, kinds):
        found = 0
        for column in tabular.text_columns(frame, columns):
            for value in frame[column].drop_nulls():
                for _, _, kind in redaction.find(value, kinds):
                    self.pii[kind] = self.pii.get(kind, 0) + 1
                    found += 1
        return found

    # --- operations: each returns the output frame (or None) and extra metrics

    def op_load(self, node, params, inputs, backend):
        reference = next(d for d in self.spec.datasets if d.id == params.dataset)
        path = resolve_within(self.workspace, reference.path)
        digest = sha256_file(path) if path.is_file() else None
        if reference.content_sha256 and digest != reference.content_sha256:
            raise ExecutionError(f"dataset {reference.id!r} changed: content hash does not match")
        limit = self.spec.resources.max_rows
        frame = ingestion.read(path, reference.format, limit=limit + 1)
        if frame.height > limit:
            raise ExecutionError(f"dataset {reference.id!r} has more than {limit} rows")
        self.sources.append(
            {"id": reference.id, "path": path.relative_to(self.workspace).as_posix(),
             "sha256": digest, "rows": frame.height, "bytes": path.stat().st_size}
        )
        offset = sum(s["rows"] for s in self.sources[:-1])
        return _number(frame).with_columns(pl.col(ROW_ID) + offset), {}

    def op_profile(self, node, params, inputs, backend):
        result = profiling.profile(_public(inputs["in"]))
        extra = {}
        if backend == "rapids-worker-gpu":  # CPU profile, cross-verified field by field on the GPU
            extra = rapids.verify_profile(_public(inputs["in"]), result, self.selector.worker)
        self.profiles[node.id] = result
        return inputs["in"], {"duplicate_rows": result["duplicate_rows"], **extra}

    def op_filter(self, node, params, inputs, backend):
        extra = {}
        if backend == "rapids-worker-gpu":
            (kept, dropped), extra = rapids.filter_rows(inputs["in"], params.column, params.op, params.value,
                                                        self.selector.worker)
        else:
            engine = cudf if backend == "cudf-gpu" else tabular
            kept, dropped = engine.filter_rows(inputs["in"], params.column, params.op, params.value)
        self.reject(node, dropped, f"filter:{params.column} {params.op}")
        return kept, extra

    def op_join(self, node, params, inputs, backend):
        joined = tabular.join(inputs["left"], inputs["right"], params.on, params.how,
                              self.spec.resources.max_rows)
        return _number(joined), {}

    def op_union(self, node, params, inputs, backend):
        left, right = _public(inputs["left"]), _public(inputs["right"])
        if sorted(left.columns) != sorted(right.columns):
            raise ExecutionError(f"union needs the same columns: {left.columns} and {right.columns}")
        if left.height + right.height > self.spec.resources.max_rows:
            raise ExecutionError("union exceeds resources.max_rows")
        try:
            return _number(pl.concat([left, right.select(left.columns)], how="vertical_relaxed")), {}
        except pl.exceptions.PolarsError as error:
            raise ExecutionError(f"union failed: {error}") from error

    def op_aggregate(self, node, params, inputs, backend):
        aggregations = [a.model_dump() for a in params.aggregations]
        extra = {}
        if backend == "rapids-worker-gpu":
            result, extra = rapids.aggregate(inputs["in"], params.group_by, aggregations, self.selector.worker)
        else:
            result = tabular.aggregate(inputs["in"], params.group_by, aggregations)
        return _number(result), extra

    def op_sql(self, node, params, inputs, backend):
        table = duckdb_sql.run_on_arrow(
            params.query, _public(inputs["in"]).to_arrow(),
            self.spec.resources.max_memory_mb, self.spec.resources.timeout_seconds,
        )
        if table.num_rows > self.spec.resources.max_rows:
            raise ExecutionError("SQL result exceeds resources.max_rows")
        return _number(pl.from_arrow(table)), {}

    def op_normalize_text(self, node, params, inputs, backend):
        return tabular.normalize_text(
            inputs["in"], params.columns, params.form, params.lowercase, params.collapse_whitespace
        ), {}

    def op_dedupe_exact(self, node, params, inputs, backend):
        extra = {}
        if backend == "rapids-worker-gpu":
            (kept, dropped), extra = rapids.dedupe_exact(inputs["in"], params.columns, self.selector.worker)
        elif backend == "native-sm120-gpu":
            from ..native import ops as native_ops

            provider = self.selector.native
            kept, dropped = native_ops.dedupe_exact(inputs["in"], params.columns, provider.library, provider.memory)
            extra = {"native": provider.identity()}   # the exact binary that produced this step's candidates
        else:
            engine = cudf if backend == "cudf-gpu" else tabular
            kept, dropped = engine.dedupe_exact(inputs["in"], params.columns)
        self.reject(node, dropped, "exact_duplicate")
        return kept, {"duplicates": dropped.height, **extra}

    def _drop_pairs(self, node, frame, pairs, reason):
        removed, ids = set(), frame[ROW_ID].to_list()
        for first, second, score in pairs:
            if first not in removed and second not in removed:
                removed.add(second)
                self.rejected.append(
                    {"row_id": ids[second], "node_id": node.id, "op": node.op, "reason": reason,
                     "kept_row_id": ids[first], "score": round(score, 4)}
                )
        keep = pl.Series([i not in removed for i in range(frame.height)], dtype=pl.Boolean)
        return frame.filter(keep), {"duplicates": len(removed)}

    def op_dedupe_near(self, node, params, inputs, backend):
        frame = inputs["in"]
        tabular.text_columns(frame, [params.column])
        pairs = similarity.near_pairs(frame[params.column].to_list(), params.threshold)
        return self._drop_pairs(node, frame, pairs, "near_duplicate")

    def op_dedupe_embedding(self, node, params, inputs, backend):
        frame = inputs["in"]
        tabular.require(frame, [params.column])
        pairs = similarity.embedding_pairs(frame[params.column].to_list(), params.threshold)
        return self._drop_pairs(node, frame, pairs, "similar_embedding")

    def op_detect_pii(self, node, params, inputs, backend):
        return inputs["in"], {"pii_candidates": self.count_pii(inputs["in"], params.columns, params.kinds)}

    def op_redact_pii(self, node, params, inputs, backend):
        frame = inputs["in"]
        found = self.count_pii(frame, params.columns, params.kinds)
        key = os.environ.get(params.key_env, "").encode() or None
        if params.mode == "hash" and not key:
            raise ExecutionError(f"hash redaction needs a secret in ${params.key_env}")
        redactor = redaction.Redactor(params.mode, key)
        frame = frame.with_columns(
            pl.col(c).map_elements(lambda v: redactor.redact(v, params.kinds), return_dtype=pl.String)
            for c in tabular.text_columns(frame, params.columns)
        )
        if params.vault_path:
            if params.mode != "pseudonymize":
                raise ExecutionError("vault_path only applies to pseudonymize mode")
            vault = resolve_within(self.workspace, params.vault_path)
            vault.parent.mkdir(parents=True, exist_ok=True)
            with open(os.open(vault, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
                json.dump(redactor.vault, handle)
        return frame, {"pii_redacted": found}

    def op_validate(self, node, params, inputs, backend):
        frame = inputs["in"]
        if not params.rules:
            blank = pl.all_horizontal(
                pl.col(c).cast(pl.String).str.strip_chars().fill_null("") == ""
                if not t.is_nested() else pl.col(c).is_null()
                for c, t in _public(frame).schema.items()
            )
            mask = frame.select(blank).to_series()
            self.reject(node, frame.filter(mask), "empty_record")
            return frame.filter(~mask), {"failed": int(mask.sum())}
        failed = 0
        for rule in params.rules:
            passed = checks.rule_mask(frame, rule.column, rule.rule, rule.value)
            bad = frame.filter(~passed)
            failed += bad.height
            if not bad.height:
                continue
            label = f"rule:{rule.column} {rule.rule}"
            if params.on_fail == "fail":
                raise ExecutionError(f"{bad.height} row(s) failed {label}")
            if params.on_fail == "warn":
                self.warnings.append(f"{node.id}: {bad.height} row(s) failed {label}")
            else:
                self.reject(node, bad, label)
                frame = frame.filter(passed)
        return frame, {"failed": failed}

    def op_route_review(self, node, params, inputs, backend):
        frame = inputs["in"]
        reasons: list[list[str]] = [[] for _ in range(frame.height)]
        if params.pii:
            for column in tabular.text_columns(frame, params.columns):
                for index, value in enumerate(frame[column].to_list()):
                    for _, _, kind in redaction.find(value or ""):
                        reasons[index].append(f"pii:{kind}")
        for rule in params.rules:
            passed = checks.rule_mask(frame, rule.column, rule.rule, rule.value)
            for index, ok in enumerate(passed):
                if not ok:
                    reasons[index].append(f"rule:{rule.column} {rule.rule}")
        masker = redaction.Redactor("mask")
        for row, why in zip(frame.iter_rows(named=True), reasons):
            if why:
                content = {k: v for k, v in row.items() if k != ROW_ID}
                if params.mask_content:
                    content = {k: masker.redact(v) if isinstance(v, str) else v for k, v in content.items()}
                self.review.append(
                    {"row_id": row.get(ROW_ID), "node_id": node.id,
                     "reasons": sorted(set(why)), "record": content}
                )
        held = pl.Series([bool(w) for w in reasons], dtype=pl.Boolean)
        return frame.filter(~held), {"review_required": int(held.sum())}

    def op_sample(self, node, params, inputs, backend):
        frame = tabular.sample(inputs["in"], params.n, params.fraction, params.seed)
        return frame, {"not_sampled": inputs["in"].height - frame.height}

    def op_split(self, node, params, inputs, backend):
        frame = inputs["in"]
        fractions = {
            k: v for k, v in
            (("train", params.train), ("validation", params.validation), ("test", params.test)) if v > 0
        }
        near = []
        if params.near_threshold and params.text_column:
            near = [(a, b) for a, b, _ in similarity.near_pairs(
                frame[params.text_column].to_list(), params.near_threshold)]
        result = tabular.split(frame, fractions, params.seed, params.group_columns,
                               params.text_column, near)
        counts = dict(result["split"].value_counts().rows())
        self.split_policy = {**params.model_dump(), "counts": counts}
        return result, {"splits": counts}

    def op_count_tokens(self, node, params, inputs, backend):
        frame = inputs["in"]
        tabular.text_columns(frame, [params.column])
        counter, description = tokenization.get_counter(params.tokenizer)
        counts = [counter(v) if v is not None else 0 for v in frame[params.column].to_list()]
        self.token_column = params.output_column
        return frame.with_columns(pl.Series(params.output_column, counts, dtype=pl.Int64)), {
            "tokens": sum(counts), "tokenizer": description}

    def op_rag_chunk(self, node, params, inputs, backend):
        chunks = preparation.rag_chunks(
            inputs["in"], params.text_column, params.id_column,
            params.max_words, params.overlap, params.metadata)
        if chunks.height > self.spec.resources.max_rows:
            raise ExecutionError("chunking exceeds resources.max_rows")
        return _number(chunks), {"chunks": chunks.height}

    def op_format_sft(self, node, params, inputs, backend):
        good, bad = preparation.sft_format(
            inputs["in"], params.instruction_column, params.response_column,
            params.style, params.system_prompt, params.keep)
        self.reject(node, bad, "blank_instruction_or_response")
        return good, {}

    def op_export(self, node, params, inputs, backend):
        frame = inputs["in"]
        for rule in self.spec.validation_rules:
            bad = int((~checks.rule_mask(frame, rule.column, rule.rule, rule.value)).sum())
            if bad:
                raise ExecutionError(f"{bad} row(s) violate {rule.column} {rule.rule}; not exported")
        for column in self.spec.expected_schema:
            actual = frame.schema.get(column.name)
            if actual is None or (column.dtype and str(actual) != column.dtype):
                raise ExecutionError(f"expected column {column.name}: {column.dtype}, got {actual}")
        path = resolve_within(self.workspace, params.path)
        fmt = params.format or ingestion.FORMATS.get(path.suffix.lower())
        if fmt not in {"parquet", "jsonl", "csv"}:
            raise ExecutionError(f"cannot export to {params.path!r}; use .parquet, .jsonl or .csv")
        if path.exists() and not self.spec.security.allow_overwrite:
            raise ExecutionError(
                f"{params.path} already exists; remove it or set security.allow_overwrite")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _public(frame)
        writers = {"parquet": data.write_parquet, "jsonl": data.write_ndjson, "csv": data.write_csv}
        try:
            writers[fmt](path)
        except pl.exceptions.PolarsError as error:
            raise ExecutionError(f"export to {fmt} failed: {error}") from error
        self.artifacts.append(describe(path, self.workspace, "dataset", data.height))
        return None, {"exported": data.height}


def _jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as handle:
        for record in records:
            handle.write(json.dumps(record, default=str) + "\n")


def _flow(run: _Run, order: list[str]) -> dict:
    """Measured record flow between nodes, for the Sankey view."""
    by_id = {n.id: n for n in run.spec.nodes}
    measured = {m["node_id"]: m for m in run.metrics}
    nodes = [{"id": i, "label": f"{by_id[i].op} ({i})"} for i in order]
    links = []
    for e in run.spec.edges:
        source = measured[e.source]
        link = {"source": e.source, "target": e.target, "value": source["rows_out"], "kind": "accepted",
                "bytes": source["bytes_out"]}
        if "tokens_out" in source:
            link["tokens"] = source["tokens_out"]
        links.append(link)
    for node_id in order:
        for kind, key in (("rejected", "rejected"), ("review", "review_required")):
            value = measured[node_id].get(key, 0)
            if value:
                bucket = f"{kind}:{node_id}"
                reason = "duplicates" if measured[node_id].get("duplicates") else kind
                nodes.append({"id": bucket, "label": f"{reason} at {node_id}"})
                links.append({"source": node_id, "target": bucket, "value": value,
                              "kind": "duplicate" if reason == "duplicates" else kind})
        for split, value in measured[node_id].get("splits", {}).items():
            nodes.append({"id": f"split:{split}", "label": split})
            link = {"source": node_id, "target": f"split:{split}", "value": value, "kind": split}
            tokens = measured[node_id].get("split_tokens", {}).get(split)
            if tokens is not None:
                link["tokens"] = tokens
            links.append(link)
    return {"unit": "records", "measured": True, "nodes": nodes, "links": links}


def execute(spec: PipelineSpec | dict, workspace: str | Path) -> dict:
    """Run a pipeline. Returns the report; writes artifacts and manifests."""
    if isinstance(spec, dict):
        spec = graph.parse(spec)
    order = graph.validate(spec)
    root = Path(workspace).resolve()
    if not root.is_dir():
        raise PipelineValidationError([f"workspace does not exist: {workspace}"])
    run = _Run(spec, root)
    nodes = {n.id: n for n in spec.nodes}
    started = time.monotonic()
    try:
        for node_id in order:
            node = nodes[node_id]
            if time.monotonic() - started > spec.resources.timeout_seconds:
                raise ExecutionError("pipeline exceeded resources.timeout_seconds")
            params = OPERATIONS[node.op].params.model_validate(node.params)
            inputs = {e.target_port: run.frames[e.source] for e in spec.edges if e.target == node_id}
            rows_in = sum(f.height for f in inputs.values())
            backend, fallback = run.selector.choose(node.op, rows_in)
            before, tick = len(run.rejected), time.perf_counter()
            try:
                output, extra = getattr(run, f"op_{node.op}")(node, params, inputs, backend)
            except EngineUnavailableError as error:
                if backend != "rapids-worker-gpu" or not spec.engine.allow_cpu_fallback:
                    raise
                # honest fallback: say so in the report; a rejected/corrupt worker response (ExecutionError) never falls back
                backend, fallback = "polars-cpu", f"RAPIDS worker could not run {node.op}: {error}"
                del run.rejected[before:]
                output, extra = getattr(run, f"op_{node.op}")(node, params, inputs, backend)
            if output is not None:
                run.frames[node_id] = output
            if fallback:
                run.warnings.append(f"{node_id}: ran on CPU ({fallback})")
            rows_out = output.height if output is not None else extra.get("exported", 0)
            column = run.token_column
            if column and output is not None and column in output.columns:
                extra["tokens_out"] = int(output[column].sum())
                if node.op == "split":
                    extra["split_tokens"] = {
                        k: int(v) for k, v in output.group_by("split").agg(pl.col(column).sum()).rows()}
            run.metrics.append({
                "node_id": node_id, "op": node.op, "backend": backend,
                "fallback_reason": fallback, "rows_in": rows_in or rows_out, "rows_out": rows_out,
                "rejected": len(run.rejected) - before,
                "bytes_out": output.estimated_size() if output is not None else 0,
                "seconds": round(time.perf_counter() - tick, 4), **extra,
            })
    except Exception as error:
        (run.directory / "error.json").write_text(
            json.dumps({"failed_at": now(), "error": str(error)}) + "\n")
        if isinstance(error, (ExecutionError, PipelineValidationError)):
            raise
        raise ExecutionError(f"{node_id}: {type(error).__name__}: {error}") from error

    _jsonl(run.directory / "rejections.jsonl", run.rejected)
    _jsonl(run.directory / "review.jsonl", run.review)
    for name, kind in (("rejections.jsonl", "rejection_manifest"), ("review.jsonl", "review_queue")):
        run.artifacts.append(describe(run.directory / name, root, kind))
    summary = reporting.build(run)
    summary["flow"] = _flow(run, order)
    (run.directory / "report.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (run.directory / "report.md").write_text(reporting.markdown(summary))
    for name in ("report.json", "report.md"):
        run.artifacts.append(describe(run.directory / name, root, "report"))
    write_manifest(run.directory / "manifest.json", {
        "run_id": run.run_id, "pipeline_id": spec.pipeline_id,
        "schema_version": spec.schema_version, "pipeline": spec.model_dump(),
        "sources": run.sources, "artifacts": run.artifacts,
    })
    return {**summary, "artifacts": run.artifacts,
            "manifest": (run.directory / "manifest.json").relative_to(root).as_posix()}
