# Changelog

## 0.1.0a3 (unreleased)

Added
- Optional isolated RAPIDS worker backend (`atalla.engines.rapids`, `atalla.engines.rapids_worker`). The
  CPU SDK never imports RAPIDS: set `ATALLA_RAPIDS_PYTHON` to the absolute path of a Python that has RAPIDS
  installed and the executor sends typed JSON requests (allowlisted `probe`, `filter`, `dedupe_exact`,
  `profile`) to a stdlib-only worker running with `python -I`. Backend name: `rapids-worker-gpu`. Inputs
  and the keep-mask travel as Parquet inside a throw-away work folder, verified by SHA-256 in both
  directions; responses are rejected unless protocol, request id, operation, backend, device, input hash,
  output hash and the GPU synchronization flag all check out. Float dedupe keys are refused (NaN and -0.0
  equality is not validated on the GPU). Evidence per step: worker source SHA-256, device, package
  versions, timing, request id.
- `rapids_worker` entry in `atalla capabilities` / `doctor`: `AVAILABLE` only after a real synchronized probe.
- CPU-only mode (`ATALLA_CPU_ONLY=1`, empty `CUDA_VISIBLE_DEVICES`) never starts a worker process.
- Failure codes: `INSUFFICIENT_DRIVER`, `NVML_MISSING`, `DEVICE_UNAVAILABLE`, `IMPORT_ERROR`, `ABI_CONFLICT`,
  `INPUT_HASH_MISMATCH`, `UNSUPPORTED_OPERATION`, `PATH_REFUSED`, `OPERATION_ERROR`.

Status
- Protocol, validation, fallback and CPU-only behavior are covered by CPU tests with a FAKE worker. No real
  GPU run of this backend exists yet; that evidence has to come from a founder-run molab session.
- An `auto` or `gpu` step that the worker cannot run falls back to the CPU only when
  `engine.allow_cpu_fallback` is set, and the report says why. A rejected or corrupt worker response never
  falls back.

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
