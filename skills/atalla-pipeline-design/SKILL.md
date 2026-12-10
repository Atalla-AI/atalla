---
name: atalla-pipeline-design
description: Design Atalla pipeline specifications. Use when composing operations into a DAG.
---

# atalla-pipeline-design

Read schemas/operations.json for operations, ports and parameters. Order: load, profile, dedupe, normalize, redact, validate, review, split, format, export. Split after deduplication and give `text_column` or `group_columns` to prevent leakage. `join` has `left` and `right` ports.
