"""AI readiness report built only from what a run actually measured."""

from ..artifacts.manifest import now

LIMITATIONS = [
    "PII detection is pattern-based; names, addresses and free-form secrets are not detected. "
    "The output is not anonymized.",
    "Near-duplicate detection is lexical, not semantic.",
    "Quality checks cover only the rules configured in this pipeline.",
]


def build(run) -> dict:
    reasons: dict[str, int] = {}
    for record in run.rejected:
        reasons[record["reason"]] = reasons.get(record["reason"], 0) + 1
    outputs = [a for a in run.artifacts if a["kind"] == "dataset"]
    backends = sorted({m["backend"] for m in run.metrics})
    duplicates = sum(m.get("duplicates", 0) for m in run.metrics)
    actions = []
    if run.review:
        actions.append(f"Review {len(run.review)} held record(s) before using the data.")
    if run.pii:
        actions.append("Spot-check redacted text for sensitive information the patterns miss.")
    if not any(m["op"] in {"validate", "route_review"} for m in run.metrics):
        actions.append("Add validation rules; none were applied.")
    if run.split_policy is None:
        actions.append("Create train/validation/test splits before training or evaluation.")
    return {
        "run_id": run.run_id,
        "pipeline_id": run.spec.pipeline_id,
        "generated_at": now(),
        "sources": run.sources,
        "original_rows": sum(s["rows"] for s in run.sources),
        "original_bytes": sum(s["bytes"] for s in run.sources),
        "outputs": outputs,
        "final_rows": sum(a["rows"] for a in outputs),
        "duplicates_removed": duplicates,
        "rejected_total": len(run.rejected),
        "rejected_by_reason": reasons,
        "review_required": len(run.review),
        "pii_candidates": run.pii,
        "history": run.metrics,
        "split_policy": run.split_policy,
        "profiles": run.profiles,
        "backends": backends,
        "warnings": run.warnings,
        "limitations": LIMITATIONS,
        "recommended_actions": actions,
    }


def markdown(report: dict) -> str:
    lines = [
        f"# AI readiness report: {report['pipeline_id']}", "",
        f"Run `{report['run_id']}`, generated {report['generated_at']}.", "",
        "## Summary", "", "| Measure | Value |", "| --- | --- |",
        f"| Source records | {report['original_rows']} |",
        f"| Source bytes | {report['original_bytes']} |",
        f"| Exported records | {report['final_rows']} |",
        f"| Duplicates removed | {report['duplicates_removed']} |",
        f"| Records rejected | {report['rejected_total']} |",
        f"| Held for review | {report['review_required']} |",
        f"| Backends | {', '.join(report['backends'])} |", "",
        "## Datasets", "",
        *[f"- source `{s['path']}`: {s['rows']} rows, sha256 `{s['sha256']}`" for s in report["sources"]],
        *[f"- output `{a['path']}`: {a['rows']} rows, sha256 `{a['sha256']}`" for a in report["outputs"]],
        "", "## Sensitive-information candidates", "",
        *([f"- {k}: {v}" for k, v in sorted(report["pii_candidates"].items())] or ["- none matched"]),
        "", "## Rejections by reason", "",
        *([f"- {k}: {v}" for k, v in sorted(report["rejected_by_reason"].items())] or ["- none"]),
        "", "## Transformation history", "",
        "| Node | Operation | Backend | Rows in | Rows out |", "| --- | --- | --- | --- | --- |",
        *[f"| {m['node_id']} | {m['op']} | {m['backend']} | {m['rows_in']} | {m['rows_out']} |"
          for m in report["history"]],
    ]
    if report["split_policy"]:
        lines += ["", "## Split policy", "", f"```json\n{report['split_policy']}\n```"]
    for title, key in (("Warnings", "warnings"), ("Limitations", "limitations"),
                       ("Recommended next actions", "recommended_actions")):
        if report[key]:
            lines += ["", f"## {title}", "", *[f"- {x}" for x in report[key]]]
    return "\n".join(lines) + "\n"
