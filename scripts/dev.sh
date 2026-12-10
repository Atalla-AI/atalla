#!/usr/bin/env bash
# Run any command with the project-local dependency folder, CPU only.
#   scripts/dev.sh install            install dependencies into $ATALLA_DEPS
#   scripts/dev.sh -m pytest -q       run python3.13 with that import path
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
deps="${ATALLA_DEPS:-$root/.deps}"
export CUDA_VISIBLE_DEVICES="" ATALLA_CPU_ONLY=1
export PYTHONPATH="$root/src:$deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == "install" ]]; then
  exec python3.13 -m pip install --target "$deps" \
    "duckdb>=1.5.6,<1.6" "polars>=2,<3" "pyarrow>=24" "pydantic>=2.11,<3" \
    "sqlglot>=30,<31" "typer>=0.24" "PyYAML>=6" "pytest>=9" "build>=1.2" \
    "jsonschema>=4.23" "mcp>=2.3,<3" "marimo>=0.26,<0.27"
fi
exec python3.13 "$@"
