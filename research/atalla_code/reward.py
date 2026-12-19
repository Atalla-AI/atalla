"""Execution-verified reward for a model-written session cell.

The cell is checked by the SDK's validator and run against a pandas-backed session (same API as the GPU session, no GPU). The validator is a
guard against mistakes and obviously unsafe text, not a sandbox: it rejects imports, definitions, unknown names and private attributes.
"""

from __future__ import annotations

import ast
import re

from atalla.session import SessionError, assistant, codegen
from atalla.session.client import api_surface

from tasks import write_tables

class _Recorder:
    """The session a cell sees: the real calls, with every computed result remembered, however the cell wrote it."""

    def __init__(self, session):
        self._session, self.results = session, []
        self.data = _Data(self)

    def __getattr__(self, name):
        return getattr(self._session, name)


class _Data:
    def __init__(self, owner):
        self._owner = owner

    def __getattr__(self, name):
        method = getattr(self._owner._session.data, name)

        def call(*args, **kwargs):
            result = method(*args, **kwargs)
            if getattr(result, "rows", None):
                self._owner.results.append(result)
            return result

        return call


WEIGHTS = {"correct": 0.45, "api": 0.15, "dependencies": 0.15, "memory": 0.10, "tools": 0.10, "provenance": 0.05}
UNSAFE = re.compile(r"__|\b(import|open|exec|eval|compile|globals|getattr|os|subprocess)\b|\.(shutdown|release|unload|restore|checkpoint)\b")


class Bench:
    """One pandas session holding every table once."""

    def __init__(self, session, folder):
        self.session, self.api = session, api_surface(None)
        self.ids = {name: session.data.load(path, name=name).id for name, path in write_tables(folder).items()}
        self.base = set(self.ids.values())

    def catalogue(self, task: dict) -> list[dict]:
        return assistant.catalogue([o for o in self.session._request("objects", {}) if o["id"] in {self.ids[t] for t in task["tables"]}], [])

    def messages(self, task: dict) -> list[dict]:
        """The same prompt the product's ``propose_cell`` sends."""
        return [{"role": "system", "content": f"Write one short Python cell for the request. Reply with a single ```python block.\n"
                                              f"{assistant.API_HELP}\n{getattr(assistant, 'CELL_HELP', '')}\nObjects: {__import__('json').dumps(self.catalogue(task))}"},
                {"role": "user", "content": task["request"]}]

    def gold(self, task: dict) -> str:
        code = task["gold"]
        for name, identifier in self.ids.items():
            code = code.replace("{" + name + "}", identifier)
        return code

    def score(self, task: dict, code: str) -> dict:
        parts = dict.fromkeys(WEIGHTS, 0.0)
        if UNSAFE.search(code):
            return {"reward": 0.0, "rejected": "unsafe", "parts": parts}
        problems = codegen.validate(code, self.api)
        if any("not allowed" in p or "syntax error" in p or "changes the session" in p for p in problems):
            return {"reward": 0.0, "rejected": problems[0][:200], "parts": parts}
        parts["dependencies"] = 1.0
        parts["tools"] = 1.0 if not problems else 0.0
        run = None
        if not problems:
            try:
                recorder = _Recorder(self.session)
                run = codegen.execute(code, recorder, self.api)
            except SessionError as error:
                problems = [str(error)]
            except Exception as error:   # a model's cell may raise anything; that is a failed answer, not a harness failure
                problems = [f"{type(error).__name__}: {error}"]
        if run is not None:
            parts["api"] = parts["memory"] = 1.0
            parts["correct"] = float(bool(recorder.results) and _same(recorder.results[-1], task))   # the final computed table
            parts["provenance"] = float(bool(run["output"].strip()) and not _hard_codes(code, task))
            self._tidy()
        return {"reward": round(sum(WEIGHTS[k] * v for k, v in parts.items()), 4), "rejected": None, "parts": parts,
                "shown": bool(parts["correct"] and run and run["output"].strip()),
                "problem": problems[0][:200] if problems else None}

    def _tidy(self) -> None:
        for item in self.session.objects():
            if item.id not in self.base:
                self.session.data.release(item.id)


def _norm(row) -> tuple:
    return tuple(round(float(v), 3) if isinstance(v, (int, float)) else str(v) for v in row)


def _same(value, task) -> bool:
    rows = getattr(value, "rows", None)
    if not rows:
        return False
    got = [_norm(r.values()) for r in rows]
    if sorted(got, key=repr) != sorted((_norm(r) for r in task["reference"]), key=repr):
        return False
    numbers = [row[-1] for row in got]
    return task["ordered"] is None or numbers == sorted(numbers, reverse=task["ordered"] == "desc")


def _hard_codes(code: str, task: dict) -> bool:
    answers = {round(float(row[-1]), 3) for row in task["reference"] if float(row[-1]) > 1000}
    return any(isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and round(float(n.value), 3) in answers
               for n in ast.walk(ast.parse(code)))


def extract(text: str) -> str:
    block = re.search(r"```(?:python)?\s*\n(.*?)(```|\Z)", text, re.S)
    return (block.group(1) if block else text).strip() + "\n"
