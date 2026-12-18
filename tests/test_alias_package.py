"""The `atalla` install name must exist at the release commit and pin exactly this SDK version (it was missing at v0.1.0-alpha.16)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_alias_matches_the_sdk_version():
    sdk = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    alias = tomllib.loads((ROOT / "packaging/atalla/pyproject.toml").read_text())["project"]
    assert alias["version"] == sdk["version"]
    assert alias["dependencies"] == [f"atalla-ai=={sdk['version']}"]
    assert (ROOT / "packaging/atalla/README.md").is_file()
