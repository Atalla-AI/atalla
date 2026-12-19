# Atalla

**From raw data to AI-ready datasets.** A Python SDK that profiles, cleans, deduplicates, redacts and prepares datasets,
and records what it did. On an NVIDIA RTX PRO 6000 Blackwell (SM 12.0) in marimo molab it also runs RAPIDS analytics and vLLM inference.

Status: **alpha** (`0.1.0a20`). On [PyPI](https://pypi.org/project/atalla-ai/) and as GitHub pre-releases.
GPU results are recorded per release at https://atalla-ai.github.io/; `raft-dask` is blocked on a single GPU.

## Install (Python 3.13, Linux)

    python3.13 -m pip install atalla==0.1.0a20
    python3.13 -m atalla --version

`atalla` is the short install name for `atalla-ai`. These are pre-releases: pin the version or pass `--pre`.
The wheel is pure Python and does not install GPU libraries. For development, `scripts/dev.sh install` and `scripts/dev.sh -m atalla doctor`.

## Atalla Studio

Studio (https://atalla-ai-studio.web.app) can drive a molab GPU with a browser alone (molab cloud mode), or connect to a runtime
you run yourself with `atalla runtime serve`. See https://atalla-ai.github.io/user-guide/studio-runtime.html.

## Persistent GPU workspace (marimo molab, RTX PRO 6000)

Datasets and the model stay on the GPU between requests. Needs the trusted RAPIDS environment (`atalla.runtime.molab_setup`) and the Atalla
vLLM build.

```python
from atalla.session import GpuSession

session = GpuSession.start(data_folders=["/marimo/data"])        # reconnects if one is already running
sales = session.data.load("/marimo/data/sales.parquet")
clean = session.data.deduplicate(sales)
session.model.load()                                              # once
answer = session.assistant.ask("Which region has the highest total revenue_cents?", datasets=[clean])
print(answer.answer, answer.code)
```

Nothing is unloaded until you call `session.data.release`, `session.model.unload` or `session.shutdown`. Answers come from typed operations on
your data; read any generated cell before you run it.

## Python

```python
from atalla import Dataset, Pipeline

result = (
    Pipeline(engine="cpu")
    .load(Dataset.from_parquet("support-tickets.parquet"))
    .profile()
    .remove_duplicates()
    .normalize_text()
    .redact_pii()
    .validate()
    .export("cleaned.parquet")
    .execute()
)
print(result["final_rows"], result["manifest"])
```

The folder holding the dataset is the workspace: nothing outside it is read or
written, and existing files are not overwritten unless you ask.

## Command line

    atalla doctor
    atalla capabilities --json
    atalla dataset profile tickets.csv
    atalla dataset deduplicate tickets.csv -o unique.parquet
    atalla dataset redact tickets.csv -o redacted.parquet
    atalla sql query "select category, count(*) from t group by 1" -t t=tickets.csv
    atalla pipeline validate|plan|run pipeline.yaml
    atalla pipeline export-marimo pipeline.yaml -o notebook.py
    atalla report generate tickets.csv --text-column customer_message
    atalla runtime serve --workspace ~/atalla-data
    atalla mcp serve --workspace ~/atalla-data

Worked example with synthetic data:

    python3.13 scripts/make_sample_data.py examples/tickets.csv
    atalla pipeline run examples/support-pipeline.yaml

## What a run records

`runs/<id>/manifest.json` (pipeline, input and output SHA-256), `rejections.jsonl`
(every removed row and why), `review.jsonl`, `report.json` and `report.md`.

## Optional NVIDIA RAPIDS worker (experimental)

The CPU SDK (Polars, DuckDB, PyArrow) is the supported baseline and never imports RAPIDS. GPU steps run in a
separate worker **process** (`atalla.engines.rapids_worker`, started with `python -I`, typed JSON plus Parquet with SHA-256 checks in both
directions), so the process that runs your pipeline never loads a GPU library. Two ways to say which Python the worker uses:

* `ATALLA_RAPIDS_PYTHON=current` (the molab-native design): the interpreter that runs the SDK. GPU wheels are added to that environment
  with ordinary `pip`, and only packages that leave the preinstalled ones untouched. Extras: `atalla-ai[gpu-cupy]` (CuPy) and
  `atalla-ai[gpu-cuvs]` (CuPy and cuVS 26.6.*), both checked with pip's resolver in a dry run against molab's preinstalled Python 3.13
  packages. cuDF, cuDF-Polars, Dask-cuDF, cuML and cuGraph are **not** extras: they cannot be added there without breaking torch's
  declared `cuda-toolkit==13.0.2` pins.
* `ATALLA_RAPIDS_PYTHON=/absolute/path/to/python`: a separate environment that has RAPIDS (for example the venv of notebook 09).

Choose `engine.preference: auto|gpu`. The worker imports only what an operation needs: `dedupe_exact` uses cuDF when the probe found it and
otherwise the CuPy-only `dedupe_exact_cupy` (exact, hash groups verified byte for byte); `jaccard_pairs` and `cuvs_search` need CuPy / cuVS
but not cuDF; `filter`, `profile` (CPU profile cross-verified on the GPU) and `aggregate` (exact functions only) need cuDF and otherwise stay on
the CPU with a reason that names cuDF (or refuse, in strict GPU mode). The report names the backend actually used per step
(`rapids-worker-gpu` or `polars-cpu`; the worker evidence names `cudf-gpu` or `cupy-gpu`). Float dedupe keys are refused on the GPU.
`atalla doctor --smoke-test` reports `rapids_worker` as `AVAILABLE` only after a real synchronized GPU probe. CPU-only mode never starts the
worker.

**Status:** protocol, routing and failure handling are tested with a fake worker, and the CuPy dedupe algorithm is tested on the CPU with
NumPy standing in for CuPy. No real GPU run of this backend has been recorded yet, and nothing here is a performance claim.

## Limits worth knowing

* PII detection covers e-mail, phone, US SSN, payment card, IPv4 and common API
  key shapes. It misses names and addresses and **does not anonymize**.
* Near-duplicate detection is lexical (MinHash), not semantic. Embedding
  deduplication needs vectors you supply and is experimental.
* `whitespace` and `regex` token counts are not model token counts.
* Data is processed in memory; size it to your RAM.

## Agent integration

`atalla mcp serve` offers eight fixed tools. Claude-compatible skills are in
[`skills/`](skills/): copy a folder to `~/.claude/skills/`.

## Name

Named in honor of Mohamed M. Atalla, who with Dawon Kahng built the first
successful MOSFET in 1959. No affiliation with their estates or employers.
