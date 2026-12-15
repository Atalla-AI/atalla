"""Immutable lineage manifests: what a pipeline revision ran against.

A manifest binds, by hash, one pipeline revision, the environment snapshot (versions, metadata and hardware fingerprints), optional notebook and model
revisions, and produced artifacts. Sealing computes ``manifest_sha256`` over everything else; any later edit is detected by ``verify``.
``restore_plan`` only ever proposes restoring the pipeline SPEC. It never proposes a package change: a managed GPU notebook's preinstalled
packages are not ours to roll back, so an environment difference is reported as a conflict for a person to read.
"""

import hashlib
import json
import re

from .compatibility import inventory
from .exceptions import AtallaError

SCHEMA = "atalla.lineage/1"
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(_canonical(spec)).hexdigest()


def build(pipeline_id: str, revision: int, spec: dict, environment: dict, *, model: dict | None = None, notebook: dict | None = None,
          artifacts: list[dict] | None = None, parent: str | None = None) -> dict:
    """``model`` needs a full 40-hex revision (a branch or tag is mutable and is refused); artifacts need sha256 digests."""
    if model is not None and not _REVISION.match(str(model.get("revision", ""))):
        raise AtallaError("a model must be pinned to a full 40-character commit revision, not a branch or tag")
    if notebook is not None and not _SHA.match(str(notebook.get("sha256", ""))):
        raise AtallaError("a notebook reference needs the sha256 of its source")
    for item in artifacts or []:
        if not _SHA.match(str(item.get("sha256", ""))):
            raise AtallaError(f"artifact {item.get('path')!r} needs a sha256")
    if parent is not None and not _SHA.match(parent):
        raise AtallaError("parent must be a manifest_sha256")
    body = {"schema": SCHEMA, "pipeline": {"id": pipeline_id, "revision": revision, "spec_sha256": spec_sha256(spec)},
            "environment": {"fingerprints": inventory.fingerprints(environment), "versions": inventory.versions_of(environment),
                            "unknown_metadata": sorted(inventory.canon(d["name"]) for d in environment["distributions"] if d.get("requires_dist") is None)},
            "model": model, "notebook": notebook, "artifacts": sorted(artifacts or [], key=lambda a: a["path"]), "parent": parent}
    body["manifest_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return body


def verify(manifest: dict) -> list[str]:
    problems = []
    if manifest.get("schema") != SCHEMA:
        problems.append(f"unknown schema {manifest.get('schema')!r}")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != manifest.get("manifest_sha256"):
        problems.append("manifest_sha256 does not match the content (edited after sealing)")
    return problems


def diff(before: dict, after: dict) -> dict:
    """What changed between two sealed manifests, split so a person can see which part moved."""
    for m in (before, after):
        if verify(m):
            raise AtallaError("refusing to diff a manifest that fails verification")
    a, b = before["environment"]["versions"], after["environment"]["versions"]
    return {
        "pipeline_spec_changed": before["pipeline"]["spec_sha256"] != after["pipeline"]["spec_sha256"],
        "pipeline_revisions": [before["pipeline"]["revision"], after["pipeline"]["revision"]],
        "environment": {"added": sorted(set(b) - set(a)), "removed": sorted(set(a) - set(b)),
                        "changed": sorted((n, a[n], b[n]) for n in set(a) & set(b) if a[n] != b[n]),
                        "metadata_fingerprint_changed": before["environment"]["fingerprints"]["metadata"] != after["environment"]["fingerprints"]["metadata"],
                        "hardware_fingerprint_changed": before["environment"]["fingerprints"]["environment"] != after["environment"]["fingerprints"]["environment"]},
        "model_changed": before["model"] != after["model"], "notebook_changed": before["notebook"] != after["notebook"],
        "artifacts_changed": before["artifacts"] != after["artifacts"],
    }


def restore_plan(target: dict, current_environment: dict) -> dict:
    """Restoring revision N means saving its spec as a NEW revision. Environment differences are reported, never acted on."""
    problems = verify(target)
    if problems:
        raise AtallaError("; ".join(problems))
    live = inventory.versions_of(current_environment)
    want = target["environment"]["versions"]
    drift = {"missing": sorted(set(want) - set(live)), "different": sorted((n, want[n], live[n]) for n in set(want) & set(live) if want[n] != live[n])}
    return {"action": "save_spec_as_new_revision", "pipeline_id": target["pipeline"]["id"], "from_revision": target["pipeline"]["revision"],
            "expected_spec_sha256": target["pipeline"]["spec_sha256"], "package_changes": [],
            "environment_conflict": bool(drift["missing"] or drift["different"]), "environment_drift": drift}
