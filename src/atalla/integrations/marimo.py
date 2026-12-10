"""Export a pipeline as a native marimo notebook. Nothing runs until clicked."""

import json

from ..core import graph
from ..core.schemas import PipelineSpec

TEMPLATE = '''import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo

    return Path, json, mo


@app.cell
def _(mo):
    mo.md("""
    # Atalla pipeline: __PIPELINE_ID__

    Put the dataset files named in the specification in the workspace folder,
    then press the button. Requires `atalla-ai`.
    """)
    return


@app.cell
def _(json):
    spec = json.loads(__SPEC__)
    return (spec,)


@app.cell
def _(mo):
    workspace = mo.ui.text(value=".", label="Workspace folder")
    run_button = mo.ui.run_button(label="Run pipeline")
    mo.vstack([workspace, run_button])
    return run_button, workspace


@app.cell
def _(Path, mo, run_button, spec, workspace):
    mo.stop(not run_button.value, mo.md("Not run yet."))
    from atalla.core import executor

    result = executor.execute(spec, Path(workspace.value))
    mo.vstack([
        mo.md(f"Exported **{result['final_rows']}** of {result['original_rows']} records."),
        mo.ui.table(result["history"]),
        mo.md(f"Manifest: `{result['manifest']}`"),
    ])
    return


if __name__ == "__main__":
    app.run()
'''


def export(spec: PipelineSpec | dict) -> str:
    if isinstance(spec, dict):
        spec = graph.parse(spec)
    graph.validate(spec)
    # repr() of the JSON text is a safe Python literal whatever the parameters contain.
    return TEMPLATE.replace("__PIPELINE_ID__", spec.pipeline_id).replace(
        "__SPEC__", repr(json.dumps(spec.model_dump()))
    )
