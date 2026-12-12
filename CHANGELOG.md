# Changelog

## 0.1.0a2 (unreleased)

Fixes
- `verify_manifest` treated manifest paths as trusted: `../x`, absolute paths and symlinks could point
  outside the root and were hashed. They are now reported as problems, and unreadable or malformed
  manifests return problems instead of raising. A recorded `bytes` mismatch is also reported.
- `profile()` copied raw most-frequent text values into `report.json` and `assess()` output, so a
  profile step before redaction could write e-mail addresses into a shared report. Sensitive-looking
  candidates are now masked in `top_values` (counts are unchanged).

Packaging
- Removed the `gpu` extra (`cudf-cu13==26.10.*`). It was never validated, and the RAPIDS 26.08 install
  tried on molab pulled CUDA 13.5 runtime packages that failed against a 13.2 driver. Install GPU
  libraries yourself and verify with `atalla capabilities --smoke-test`. Migration: drop `[gpu]` from installs.
- Build and smoke checks for the wheel and sdist, a manual-only GitHub release workflow (GitHub
  releases only; nothing is published to PyPI or any other index).

## 0.1.0a1

First alpha: CPU pipelines (Polars, DuckDB), PII pattern redaction, exact and
lexical near-duplicate removal, leakage-aware splits, RAG chunking, chat JSONL,
quality reports, manifests, CLI, loopback runtime, marimo export, MCP tools.
cuDF and Sirius adapters are experimental and have not run on a GPU.
