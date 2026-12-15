"""Local project, dataset, pipeline and run storage inside one folder."""

import hashlib
import json
import re
import secrets
import threading
from pathlib import Path

from ..artifacts.manifest import now
from ..datasets.ingestion import FORMATS
from ..exceptions import AtallaError, ConflictError, SecurityError
from ..security.paths import resolve_within

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$")
IDENT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAVE_LOCK = threading.Lock()


def _ident(value: str) -> str:
    if not isinstance(value, str) or not IDENT.match(value):
        raise SecurityError(f"invalid identifier {value!r}")
    return value


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in ("datasets", "runs", "exports", ".atalla/pipelines"):
            self.path(folder).mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        return resolve_within(self.root, relative)

    # datasets
    def datasets(self) -> list[dict]:
        found = {}
        for file in sorted(self.path("datasets").iterdir()):
            if file.suffix.lower() not in FORMATS or file.is_symlink():
                continue
            identifier = re.sub(r"[^A-Za-z0-9_]", "_", file.stem)
            if not identifier[:1].isalpha():
                identifier = f"d_{identifier}"
            while identifier in found:
                identifier += "_2"
            found[identifier] = {
                "id": identifier, "name": file.name, "path": f"datasets/{file.name}",
                "format": FORMATS[file.suffix.lower()], "bytes": file.stat().st_size,
                "modified": file.stat().st_mtime,
            }
        return list(found.values())

    def dataset(self, identifier: str) -> dict:
        for item in self.datasets():
            if item["id"] == identifier:
                return item
        raise AtallaError(f"unknown dataset {identifier!r}")

    def dataset_path(self, identifier: str) -> Path:
        return self.path(self.dataset(identifier)["path"])

    def add_dataset(self, name: str, content: bytes) -> dict:
        if not NAME.match(name) or Path(name).suffix.lower() not in FORMATS:
            raise SecurityError(f"use a simple file name ending in one of {sorted(FORMATS)}")
        target = self.path(f"datasets/{name}")
        try:
            with open(target, "xb") as handle:
                handle.write(content)
        except FileExistsError:
            raise AtallaError(f"{name} already exists; datasets are immutable") from None
        return next(d for d in self.datasets() if d["name"] == name)

    def delete_dataset(self, identifier: str) -> None:
        self.dataset_path(identifier).unlink()

    def sql_tables(self) -> dict[str, tuple[str, str]]:
        return {
            d["id"]: (str(self.path(d["path"])), d["format"])
            for d in self.datasets() if d["format"] in {"csv", "jsonl", "parquet"}
        }

    # JSON documents
    def _read(self, relative: str, default):
        file = self.path(relative)
        return json.loads(file.read_text()) if file.is_file() else default

    def _write(self, relative: str, value) -> None:
        file = self.path(relative)
        temporary = file.with_name(f"{file.name}.{secrets.token_hex(4)}.tmp")
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(file)

    def projects(self) -> list[dict]:
        return self._read(".atalla/projects.json", [])

    def save_project(self, body: dict) -> dict:
        projects = self.projects()
        allowed = ("name", "description", "archived", "datasets", "pipelines", "artifacts")
        changes = {k: body[k] for k in allowed if k in body}
        if "name" in changes and not str(changes["name"]).strip():
            raise AtallaError("a project needs a name")
        if body.get("id"):
            project = next((p for p in projects if p["id"] == body["id"]), None)
            if project is None:
                raise AtallaError("unknown project")
        else:
            if "name" not in changes:
                raise AtallaError("a project needs a name")
            project = {"id": secrets.token_hex(8), "owner": "local", "created_at": now(),
                       "description": "", "archived": False, "datasets": [],
                       "pipelines": [], "artifacts": []}
            projects.append(project)
        project.update(changes, updated_at=now())
        self._write(".atalla/projects.json", projects)
        return project

    def pipelines(self) -> list[dict]:
        return [json.loads(f.read_text()) for f in sorted(self.path(".atalla/pipelines").glob("*.json"))]

    def save_pipeline(self, spec: dict, layout: dict | None = None, expected_revision: int | None = None, request_id: str | None = None) -> dict:
        """Save the next revision. ``expected_revision`` (optimistic concurrency) refuses a save made against a stale revision with ConflictError;
        ``request_id`` makes a replay idempotent (the same id returns the revision it created and writes nothing). Every revision is kept in history."""
        identifier = _ident(spec.get("pipeline_id"))
        if request_id is not None:
            _ident(request_id)
        with _SAVE_LOCK:
            previous = self._read(f".atalla/pipelines/{identifier}.json", {"revision": 0})
            if request_id is not None:
                for item in self._history_documents(identifier):
                    if item.get("request_id") == request_id:
                        return item
            if expected_revision is not None and expected_revision != previous["revision"]:
                raise ConflictError(f"stale revision: the pipeline is at revision {previous['revision']}, not {expected_revision}")
            body = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
            document = {"pipeline_id": identifier, "revision": previous["revision"] + 1, "parent_revision": previous["revision"] or None,
                        "updated_at": now(), "spec": spec, "layout": layout or {}, "request_id": request_id, "spec_sha256": hashlib.sha256(body).hexdigest()}
            self.path(f".atalla/pipeline-history/{identifier}").mkdir(parents=True, exist_ok=True)
            self._write(f".atalla/pipeline-history/{identifier}/{document['revision']:06d}.json", document)
            self._write(f".atalla/pipelines/{identifier}.json", document)
            return document

    def _history_documents(self, identifier: str) -> list[dict]:
        folder = self.path(f".atalla/pipeline-history/{_ident(identifier)}")
        return [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))] if folder.is_dir() else []

    def pipeline_history(self, identifier: str) -> list[dict]:
        """Revisions, newest first, without the (large) spec bodies; use ``pipeline_revision`` for one spec."""
        return [{k: d.get(k) for k in ("pipeline_id", "revision", "parent_revision", "updated_at", "request_id", "spec_sha256")} for d in reversed(self._history_documents(identifier))]

    def pipeline_revision(self, identifier: str, revision: int) -> dict:
        for item in self._history_documents(identifier):
            if item["revision"] == revision:
                return item
        raise AtallaError("unknown revision")

    # runs, artifacts, review
    def runs(self) -> list[dict]:
        found = []
        for manifest in sorted(self.path("runs").glob("*/manifest.json"), reverse=True):
            data = json.loads(manifest.read_text())
            found.append({k: data[k] for k in ("run_id", "pipeline_id", "created_at", "artifacts")})
        return found

    def report(self, run_id: str) -> dict:
        report = self._read(f"runs/{_ident(run_id)}/report.json", None)
        if report is None:
            raise AtallaError("unknown run")
        return report

    def review(self, run_id: str) -> list[dict]:
        file = self.path(f"runs/{_ident(run_id)}/review.jsonl")
        if not file.is_file():
            raise AtallaError("unknown run")
        decisions = self._read(f"runs/{run_id}/decisions.json", {})
        items = [json.loads(line) for line in file.read_text().splitlines()]
        for item in items:
            item["decision"] = decisions.get(f"{item['node_id']}:{item['row_id']}")
        return items

    def decide(self, run_id: str, node_id: str, row_id: int, decision: str) -> dict:
        if decision not in {"accept", "reject"}:
            raise AtallaError("decision must be accept or reject")
        key = f"{node_id}:{row_id}"
        if not any(f"{i['node_id']}:{i['row_id']}" == key for i in self.review(run_id)):
            raise AtallaError("no such review item")
        decisions = self._read(f"runs/{run_id}/decisions.json", {})
        decisions[key] = decision
        self._write(f"runs/{run_id}/decisions.json", decisions)
        accepted = [i["record"] for i in self.review(run_id) if i["decision"] == "accept"]
        self.path(f"runs/{run_id}/reviewed-accepted.jsonl").write_text(
            "".join(json.dumps(r, default=str) + "\n" for r in accepted))
        return {"saved": True, "accepted": len(accepted)}
