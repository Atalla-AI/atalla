"""Read-only dataset assessment: nothing is modified or removed."""

from ..ai import similarity
from ..datasets import ingestion, profiling
from ..security import redaction
from ..transforms import tabular
from . import checks

NEAR_LIMIT = 20_000


def assess(path, label_column: str | None = None, text_column: str | None = None) -> dict:
    frame = ingestion.read(path)
    findings: dict[str, int] = {}
    pii_rows = []
    texts = tabular.text_columns(frame, None)
    for column in texts:
        for index, value in enumerate(frame[column].to_list()):
            for _, _, kind in redaction.find(value or ""):
                findings[kind] = findings.get(kind, 0) + 1
                if len(pii_rows) < 100:
                    pii_rows.append({"row": index, "column": column, "kind": kind})
    report = {
        "profile": profiling.profile(frame),
        "pii_candidates": findings,
        "pii_locations": pii_rows,
        "outliers": checks.outliers(frame),
        "imbalance": checks.imbalance(frame, label_column) if label_column else None,
        "near_duplicates": None,
        "contamination": None,
        "notes": [],
    }
    if text_column:
        tabular.text_columns(frame, [text_column])
        if frame.height <= NEAR_LIMIT:
            report["near_duplicates"] = [
                {"row": a, "other_row": b, "score": round(s, 3)}
                for a, b, s in similarity.near_pairs(frame[text_column].to_list())[:200]
            ]
        else:
            report["notes"].append(f"near-duplicate scan skipped above {NEAR_LIMIT} rows")
        if "split" in frame.columns:
            report["contamination"] = checks.contamination(frame, text_column)
    return report
