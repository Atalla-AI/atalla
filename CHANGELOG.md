# Changelog

## 0.1.0a22

Changed
- `Qwen/Qwen3.5-27B-FP8` is admitted for the vLLM backend (`validated_backends=("vllm",)`): 12 engine checks through the session chat path from the
  installed a21 wheel on an RTX PRO 6000 Blackwell, synthetic prompts, one session (evidence record in atalla-operations `dec29/`). Studio now labels
  its replies GPU_VALIDATED instead of UNVERIFIED. Not a latency benchmark.

Fixed
- The model worker reports vLLM's finish reason: `length` when the token cap ended the reply (it always said `stop`).

## 0.1.0a21

Added
- `atalla.login(code, backend="asgi"|"legacy")`: the backend is chosen explicitly and never swapped silently. Before a running Studio worker is
  stopped, a separate interpreter checks that the replacement can start (`atalla.runtime.cloud_worker.preflight`); the first failing module is
  named (for example `pydantic_core._pydantic_core`) and the running worker is left untouched.
- The worker state (`atalla.status()`) reports the SDK version, the source directory, the Python version and the backend that are actually running.
- `studio` extra: `pip install "atalla-ai[studio]"` = the worker (cryptography) plus the ASGI runtime (fastapi, uvicorn, anyio).
- Relay streaming: the first text leaves at once and later fragments are coalesced for 100 ms (was a 0.3 s sleep per chunk); a streaming listener
  wakes an idle worker as soon as a request is written; one briefing per 5 s per session; exact token counts through the adaptive engine.

- `python -m atalla.runtime.asgi_overlay TARGET`: builds an isolated overlay with only the pure-Python ASGI packages (fastapi, starlette, ...), never pydantic or
  other compiled packages the base environment owns; an existing folder is moved aside, not deleted.

- `molab_setup.status()` no longer reports an overlay READY when its compiled libraries are gone. molab restores `/marimo` without `.so` files (every `.py`
  and the package metadata survive, so the folder looked complete): the state is now UNTRUSTED with the reason. Install RAPIDS and other compiled
  packages into a folder that is not synchronised (for example under `/tmp`); pure-Python overlays may stay under `/marimo`.

Troubleshooting
- `ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'`: a folder on `PYTHONPATH` holds a copy of pydantic whose compiled
  extension is missing (molab restores `/marimo` without `.so` files after a restart), and it shadows the working one. Do not copy packages by hand; install with
  `pip install "atalla-ai[studio]"` into the notebook's environment, or remove the folder from `PYTHONPATH`.

## 0.1.0a20

Fixed
- Studio chat now tells the resident model about its session (model, GPU, libraries, objects with their lineage, recent job times), so it can
  describe the RAPIDS and Atalla operations. Before, it knew nothing about the session.
- The chat status names the served model first, so Studio no longer selects a different allowlisted model in its picker.
- `assistant.ask` can answer questions about the model and the session ("which model is this?") instead of "no information".
- `ask` no longer drops older objects after the newest twelve: the catalogue is bounded by size, and objects named in the question come first.
- Replies are asked for in plain text (Studio shows Markdown literally), prefer the de-duplicated table for totals, and name their source.

Added

- `python -m atalla.session.mcp`: a Model Context Protocol server with seven typed tools over a running session (no load, code, release,
  unload or shutdown). `atalla.session.reference.search` looks up the installed session API (lexical, not an embedding index).
- `assistant.propose_cell`: the prompt now shows four short examples. Measured with the resident Qwen3.5-4B (research/atalla_code): correct
  cells 25/100 to 85/100 on templated requests and 4/24 to 13/24 on hand-written ones; the latter two sets were used to choose the prompt.
- research/atalla_code: execution-verified tasks, reward harness and a small LoRA/GRPO run. No model is shipped.

## 0.1.0a19

Added
- `atalla.session`: a persistent GPU workspace on a molab notebook host. A supervisor keeps a RAPIDS data worker and a vLLM model worker alive
  between requests, so datasets, cuML models, cuVS indexes and the loaded model survive cell reruns and Studio reconnects. Typed operations,
  owner-only Unix socket, memory admission (model share, data share, headroom), stale-handle errors, checkpoint and restore. `atalla session
  start|status|checkpoint|stop`.
- A grounded assistant: the model sees object metadata, chooses typed operations that are validated against the real schema, and answers from
  the measured results; numbers not found in any result are flagged. Notebook cells are rendered from validated calls, or written by the model
  and checked against the installed SDK before the user may run them. The check is a guard against mistakes, not a sandbox.
- Studio routes `workspace/*`; chat uses the session's already loaded model.

Changed
- **Breaking (cloud mode):** the relay worker now signs in to Firebase anonymously and claims the session with a proof derived from the connect
  code. A session path alone no longer permits any read, write or delete. The connect code carries the web app's public API key, so this SDK and
  the matching Studio must be used together; a18 and earlier workers are refused by the new database rules.

Fixed
- A request refused because the model was busy no longer uses up its request id (the first message after Stop failed).
- The PyPI description no longer says the package is not on PyPI.

Known limits
- One GPU, one owner, one generation at a time. GPU objects do not survive the sandbox, the worker process or a restart; restore from a checkpoint
  gives new ids. `raft-dask` remains blocked on a single GPU.

## 0.1.0a18

- molab: the installer adds cuCIM 26.12.0 in its own hash-pinned folder after the RAPIDS overlay is verified, and analytics jobs use it. On an
  existing READY environment, "prepare" installs only the add-on. raft-dask remains BLOCKED on a single GPU.

## 0.1.0a17

- molab cloud mode (`atalla.runtime.cloud_worker`): a worker on the notebook host serves the deployed Studio through a Firebase Realtime Database
  relay with end-to-end encryption. No runtime, port or process is needed on the user's computer. The `atalla runtime serve` path is unchanged.
- The `atalla` install name is part of the release commit again (it was missing at `v0.1.0-alpha.16`), and `pypi.yml` checks the versions first.
- New extra `worker` (`cryptography`).

## 0.1.0a16

Fixed
- The runtime no longer raises a second error when the browser disconnects while a response is written.
- A new Pair session is picked up without restarting the runtime; ended sandboxes and refused tokens are reported as such.
- A GPU job is refused until the RAPIDS environment is READY, instead of failing inside the worker.

Added
- `atalla.runtime.molab_setup`: the single installer and readiness check for the hash-pinned RAPIDS overlay, used by notebook 25, the
  runtime (`/api/gpu/provision`) and Studio.
- `atalla runtime doctor`, a one-click Studio connect link and `atalla runtime serve --open`.

Changed
- The word "local" is gone from product text and identifiers: `atalla.runtime.local_api` is now `atalla.runtime.api`, the health mode is
  `runtime`, the chat workspace id is `default` and new projects are owned by `workspace`.

## 0.1.0a15 (unreleased)

- Security (atalla#10): the dependency dry run no longer runs a build backend for a transitive direct-URL source dependency; it refuses and reports it. Affects a14 and earlier.

## 0.1.0a14 (candidate, unreleased)

Includes the unreleased 0.1.0a13 candidate (commit cbe1104, published only to Hugging Face).

Fixed
- The RAPIDS worker runs with `python -I`, which ignores `PYTHONPATH`, so an overlay folder was invisible to it. `ATALLA_RAPIDS_OVERLAY`
  (or `RapidsWorker(overlay=...)`) now names it explicitly (GPU run 2026-12-17: every RAPIDS operation reported `cupy` missing).
- vLLM generation: cancel and a new wall-clock `request_timeout_s` take effect while the engine is silent; the prompt is fitted to the context
  window; `close()` stops a generation in progress before shutting down; the finish reason is vLLM's; a dead engine reports `ERROR`.
- Tool proposals: argument types and dataset access are validated, and approval is refused when the dataset is gone.
- RAPIDS: a user column named `__pos`/`__size` is no longer overwritten by dedupe or aggregation; `n_unique` counts null and an all-null
  `sum` is 0, as on the CPU engine (checked CPU against GPU on SM120 from the source tree).
- An overlay folder writable by its group is refused. A cancelled chat no longer runs or returns a tool proposal. A failing Transformers
  generation thread raises instead of hanging. Remote adapter: cleartext http only to loopback; an unsendable credential is not echoed.
  Native numeric scan refuses a short validity mask; a missing NumPy falls back to CPU.

Added
- `python -m atalla.inference.admission`: installed-stack report (versions, shadowed copies, RECORD hashes, import origins).
- `datasets/profile` reports which backend stands behind it; with a RAPIDS worker configured the exactly reproducible fields are GPU-verified.

## 0.1.0a12 (candidate, unreleased)

Added
- `atalla.inference.VllmEngine` with a real `VllmBackend` for vLLM 0.25.1 (commit 752a3a50): private event-loop thread, streaming deltas, abort on
  cancel, errors propagated, `token=False`, `trust_remote_code=False`, TP1/PP1. Its load path stays UNVERIFIED until an Atalla-qualified SM120 build
  runs on the GPU; an injected backend is labelled MOCKED. `TransformersEngine` is unchanged and remains the reference backend.
- Candidate only: nothing here is a release. a11 is unchanged.

## 0.1.0a11 (unreleased)

0.1.0a10 was never released: its tag `v0.1.0-alpha.10` was pushed on a CI-green commit, but a first release attempt failed (the tag was not yet
fetched locally when the workflow was started) and left failing `build` check runs on the commit; the tag verifier counted them and refused every
retry. Fixed here: release.yml's own job names are never counted as CI (CI jobs still all have to pass), with a guard that ci.yml uses none of those
names. The tag stays as an unreleased marker and is not reused. Everything listed for a10 ships in a11.

## 0.1.0a10 (never released; shipped in a11)

Fixed (found by running notebook 24 against the released a9 on the same RTX PRO 6000 Blackwell session)
- cuVS import in the worker still failed with `libnvrtc.so.13: cannot open shared object file`: the NVRTC wheel is now in the by-path preload list of
  `preload_nvidia_libs` (before nvJitLink). Verified on the device through the installed a9 client with the patched worker: cuVS recall@5 = 1.0
  for sqeuclidean and inner_product and GPU Jaccard equal to the CPU reference.

## 0.1.0a9 (released 2026-12-14; GPU Jaccard fixed, cuVS still blocked on molab by the missing NVRTC preload, see a10)

Fixed (found by the first real GPU execution of the released a8 worker, NVIDIA RTX PRO 6000 Blackwell, CuPy 14.2.0)
- `jaccard_pairs` worker operation: `cupyx.scipy.sparse` accepts only bool/float/complex data, so the int32 incidence matrix made every GPU
  Jaccard request fail with `OPERATION_ERROR: ValueError: Only bool, float32, float64, complex64 and complex128 are supported`. The matrix is now
  float64 (exact for these integer counts) and the sizes and shared counts are converted back to int64 before the exact integer threshold test.
- cuVS on molab (found by running notebook 24's profile on the device): the worker could not import cuVS (`libnccl.so.2` / `libcublas.so.13` not found).
  The cuVS wheels locate the NVIDIA libraries through an RPATH beside themselves or `LD_LIBRARY_PATH`; molab keeps those wheels in the base
  site-packages while the cuVS wheels are installed in the notebook environment, and the worker deliberately does not inherit `LD_LIBRARY_PATH`.
  The worker now opens the installed NVIDIA wheels' libraries (nvJitLink, cuBLAS, cuSPARSE, cuSOLVER, cuRAND, NCCL) by absolute path with ctypes
  before importing cuVS (`preload_nvidia_libs`, diagnostic result, never fatal). The SDK sets no environment variable and no library path.
- Known and unchanged: the GPU `dedupe_exact` operations refuse an empty frame (`UNSUPPORTED_OPERATION: rows must be 1..5000000`); this is a documented
  explicit rejection, not a silent fallback.

## 0.1.0a8 (unreleased)

0.1.0a7 was never released: its tag `v0.1.0-alpha.7` was pushed, but the release workflow stopped at its own tag check (the run counted its own
running job as unfinished CI) before building any asset. The tag stays as an unreleased marker and is not reused. Fixed here: the tag verifier
ignores the release run's own jobs. Everything listed below for a7 ships in a8.

### Release (carried from a7)

Added (release wheel identity; CPU alpha, GitHub-only)
- `atalla.compatibility.release` (standard library + `packaging`, never imports `atalla`): validates a pinned release descriptor, downloads the wheel and
  `release-manifest.json` from official GitHub release URLs only (redirect hosts checked, size capped), inspects the wheel without installing it
  (name/version/tag, `RECORD` hashes for every member, no bytecode or compiled files), checks the wheel's requirements against the environment it will
  be installed into, and verifies an installed SDK against `RECORD` rows, duplicates, unrecorded files, `direct_url.json` and import origin.
  Hashes and the manifest bind bytes to the PINNED descriptor; they are not a signature.
- Release workflow: `release-manifest.json`, `SHA256SUMS`, `release-validation.json`, `compatibility-profiles.json`, GitHub build attestation of the wheel
  and sdist (separate job, narrowly scoped permissions), draft staging with a download check before publication, and a post-publication install smoke
  from the real release URL.
- `atalla env resolve --modeled`: for a host that is NOT the snapshot's environment. Found by running the real molab inventory of 2026-12-13 through the
  planner on a laptop: the laptop lacked two baseline packages, so pip proposed them and the verifier called them replaced. Modeled mode resolves with
  `--ignore-installed`, drops entries that equal a baseline distribution exactly, keeps any different version as a real change, labels the result
  `modeled` and never allows installation.
- Tests no longer contain a developer's home path.

## 0.1.0a6

Added (dry-run resolver)
- `atalla env resolve`: runs `pip install --dry-run --report` with every baseline distribution pinned in a constraints file (so pip cannot propose a
  baseline change), refuses option-like and direct-URL requirements, classifies resolver failure separately from network/wheel/permission/hardware
  failures, sanitises diagnostics, and hands the report to the same verifier. A profile plan never changes the profile's channel.
- Critical-package scan list corrected to the real `-cu13` distribution names.

Added (upstream monitoring; metadata only, never promotes a profile)
- `atalla env scan|drift|issues`: reads PyPI JSON, the NVIDIA simple index and GitHub releases through one allowlisted, size-capped, budgeted,
  ETag-conditional fetcher (nothing is installed to learn metadata). Per package it records versions, release dates, yanked state, Requires-Python,
  Requires-Dist (null = unknown, [] = none), wheel tags and sha256, CUDA suffix. `drift` reports new releases, same-version dependency-edge changes,
  yanks, removed baseline versions, new transitive packages, stale snapshot/scan and incomplete scans; upstream-unavailable is a distinct state.
  `issues` plans deduplicated, bounded issue proposals keyed by fingerprint.

Hardened (compatibility engine; CPU-only, no GPU validation)
- Three fingerprints per snapshot: `versions` (the old `fingerprint`), `metadata` (Requires-Dist digests, extras, wheel tags, RECORD digest: moves
  when dependency edges change even if no version does) and `environment` (Python ABI, platform, GPU model/architecture/driver, observed runtime API).
  `env diff` reports `metadata_changed_same_version`. Unknown metadata (`null`) is distinct from empty (`[]`).
- Plan verifier: real wheel ABI/platform tag check against the target (not the file suffix), wheel name/version identity, `Requires-Python`,
  64-hex SHA-256 syntax, malformed/ambiguous metadata, unknown extras, target-only marker evaluation (unobserved fields are undeterminable,
  never inherited from the host), pre-existing conflicts block when they touch the requested closure, opt-in NVIDIA index scoped to NVIDIA/RAPIDS names.
- `env check-plan` (freshness, environment and artifact identity) and `env install` (explicit confirmation, hashed wheels, `--no-deps`; a partial
  failure is reported `DIRTY` and never rolled back). Diagnostics are sanitised (credentials, query strings, home/temp paths, tokens, UUIDs).
- Tests: 97 compatibility tests, 9 caught mutations (each asserted to change the source) plus 9 phase-2 scenarios beside the frozen 28.

## 0.1.0a5 (unreleased)

Added (read-only dependency compatibility engine; CPU-only, nothing here installs anything or proves GPU compatibility)
- `atalla env snapshot|diff|plan|verify|validate-evidence|profiles|report|doctor`, backed by `atalla.compatibility`: strict `pip list`
  parser (rejects malformed rows, bad versions, duplicates), live inventory (importlib.metadata, sanitised, fingerprinted), a plan verifier for
  `pip install --dry-run --report` output that rebuilds the whole requirement graph with markers and extras to a fixed point, refuses any
  change/replacement of a baseline distribution, non-wheel/unhashed/untrusted/yanked artifacts, and never treats unknown metadata as proof
  (status `UNVERIFIED`). Exit codes: 0 accept, 3 blocked/unverified, 2 invalid input.
- Profiles (`cpu`, `molab-native-cupy`, `molab-native-cuvs`, `full-rapids` (blocked), `native-sm120-experimental`) with channels; `stable` stays
  null until real GPU evidence exists. Evidence validator rejects stale, mixed-identity, CPU-backed or fake GPU claims.
- Metrics A/B/C with denominators and Wilson intervals; 28 frozen planner scenarios.
- New dependency: `packaging>=24` (already in molab's environment).

Changed (RAPIDS worker, still experimental; no real GPU run of any of this exists)
- The worker runs in the notebook's OWN environment: `ATALLA_RAPIDS_PYTHON=current` names the interpreter that runs the SDK (an absolute
  path to another Python still works, for example the isolated venv of notebook 09). It is still a fresh worker process (`python -I`),
  so the notebook kernel never imports a GPU library. Evidence records `same_interpreter`.
- Worker v3 imports only what an operation needs: `jaccard_pairs`, `cuvs_search` and the new `dedupe_exact_cupy` need CuPy (and cuVS)
  but NOT cuDF; Parquet in/out goes through PyArrow for them. `probe` smoke-tests `components` (default CuPy) and reports `detect`ed
  components (cuDF, cuVS) as available or not, never as an error. Its backend label is `rapids-diagnostic-gpu`.
- `dedupe_exact_cupy` (backend `cupy-gpu`): exact first-occurrence dedupe of integer, boolean, date and string keys (null equals null) with
  a 128-bit hash for grouping and a byte-for-byte verification of every group; a hash collision raises `HASH_COLLISION` instead of
  returning a wrong mask. Bounded to 5,000,000 rows and 64 MiB of key text. `rapids.dedupe_exact(..., engine="auto"|"cudf"|"cupy")`.
- Backend selection looks at what the probe found: without cuDF, `dedupe_exact` steps use the CuPy path and `filter`/`profile`/`aggregate`
  fall back (when allowed) with a reason that names cuDF, or refuse in strict GPU mode.
- Extras `gpu-cupy` and `gpu-cuvs`: packages whose installation leaves molab's preinstalled packages unchanged (checked with pip's resolver
  in a dry run). cuDF-based extras are deliberately absent.

## 0.1.0a4 (unreleased)

Added (RAPIDS worker, still experimental; no real GPU run of any of this exists)
- Executor steps through the worker: `profile` (the CPU profile cross-verified on the GPU for rows, non-float null counts,
  string blank counts and, without float columns, duplicate rows; the evidence lists `gpu_verified_fields` and `cpu_only_fields`;
  a disagreement aborts the run and never falls back) and `aggregate` (count/min/max/n_unique and integer sum, CPU group order and
  dtypes; float sum/mean/median are refused rather than approximated).
- Worker API functions (not pipeline steps): `rapids.jaccard_pairs` (exact lexical Jaccard with a CuPy sparse product, integer threshold
  comparison, bounded to 20,000 rows and 1,000,000 pairs, with `jaccard_pairs_cpu` as the exact reference), `rapids.cuvs_search`
  (isolated cuVS brute-force top-k checked against a float64 NumPy reference: tie/rounding tolerance, distance error, recall@k) and
  `rapids.diagnostic` for cuDF-Polars `GPUEngine(raise_on_fail=True)`, Dask-cuDF, RMM, cuML KMeans and cuGraph PageRank.
- Backend labels name the stack that did the work: `cudf-gpu`, `cupy-gpu`, `cuvs-gpu`, `rapids-diagnostic-gpu`; the client rejects a
  response whose backend does not match the operation.
- `verify_manifest(strict=True)` release gate (known version, non-empty list, well-formed SHA-256, integer `bytes`); duplicate paths are
  always reported. The default mode keeps accepting older manifests.
- `scripts/verify_release_tag.py` and a release-workflow step: the tag must be on `origin/main` and its commit must have passing check runs.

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
