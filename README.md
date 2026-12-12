# Atalla

**From raw data to AI-ready datasets.** A local-first Python SDK that profiles,
cleans, deduplicates, redacts and prepares datasets, and records what it did.

Status: **alpha** (`0.1.0a2`), CPU engines. Distributed through GitHub releases only (never PyPI).
cuDF and Sirius adapters are experimental and untested on a GPU.

## Install from a GitHub release (no PyPI)

Releases are published only as assets of this repository (`gh release download` or the Releases page):

    sha256sum -c SHA256SUMS                      # verify the download
    python3.13 -m pip install --target ./deps atalla_ai-*-py3-none-any.whl
    PYTHONPATH=$PWD/deps python3.13 -m atalla --version

Requires Python 3.13 (`>=3.13,<3.14`). The wheel is pure Python. There is no `gpu` extra: install and
verify GPU libraries yourself (`atalla capabilities --smoke-test`); none is validated by this project yet.

## Install (Python 3.13)

    git clone https://github.com/Atalla-AI/atalla && cd atalla
    python3.13 -m pip install --target ./.deps .
    export PYTHONPATH=$PWD/.deps

or, for development, `scripts/dev.sh install` and `scripts/dev.sh -m atalla doctor`.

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
