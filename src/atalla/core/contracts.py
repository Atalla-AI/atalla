"""Generate the shared contracts consumed by the frontend and API."""

import json
from pathlib import Path

from .registry import OPERATIONS
from .schemas import SCHEMA_VERSION, PipelineSpec


def contracts() -> dict[str, dict]:
    return {
        "pipeline.schema.json": PipelineSpec.model_json_schema(),
        "operations.json": {"schema_version": SCHEMA_VERSION,
                            "operations": [o.describe() for o in OPERATIONS.values()]},
    }


def write_schemas(directory: str | Path) -> None:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in contracts().items():
        (folder / name).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
