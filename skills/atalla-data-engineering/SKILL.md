---
name: atalla-data-engineering
description: Clean and prepare datasets with Atalla. Use when a user wants to profile, clean, deduplicate or export CSV, JSONL or Parquet data reproducibly.
---

# atalla-data-engineering

1. Inspect: `atalla dataset profile FILE --json`.
2. Write a pipeline YAML (see examples/support-pipeline.yaml).
3. `atalla pipeline validate`, then `plan`, then `run`.
4. Report the numbers from the result, and the manifest path. Never invent counts.

Datasets are never modified in place. Removed rows are listed in rejections.jsonl.
