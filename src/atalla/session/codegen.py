"""Notebook cells for the session API: rendered from validated tool calls, or checked when a model wrote them.

``validate`` is a guard against model mistakes and obviously unsafe text, NOT a sandbox. A cell runs in the user's own notebook kernel and only
after the user has read and approved it; it is never executed on behalf of a remote caller.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import io
import json
import contextlib

from .protocol import SessionError

SAFE_BUILTINS = ("abs", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "print", "range", "round", "sorted", "str",
                 "sum", "tuple", "zip")
FORBIDDEN_METHODS = ("shutdown", "release", "unload", "restore", "checkpoint", "run_cell")
VALUE_ATTRIBUTES = ("rows", "id", "columns", "name", "info", "kind", "version", "lineage", "answer", "items", "get", "keys", "values", "append",
                    "join", "format")
NODES = (ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Attribute, ast.Call, ast.Constant, ast.List, ast.Dict, ast.Tuple,
         ast.keyword, ast.Subscript, ast.Slice, ast.ListComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.BinOp, ast.UnaryOp,
         ast.BoolOp, ast.Compare, ast.IfExp, ast.If, ast.For, ast.JoinedStr, ast.FormattedValue, ast.Load, ast.Store, ast.operator,
         ast.unaryop, ast.boolop, ast.cmpop)


def render(calls: list[dict], suffix: str) -> str:
    """The cell that repeats exactly these calls. Names carry ``suffix`` so two generated cells never define the same marimo variable."""
    lines = ["# Generated from validated tool calls. Read it, then run it."]
    for number, call in enumerate(calls, 1):
        name, target = f"result_{suffix}_{number}", json.dumps(call["object"])
        arguments = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
        method = call["tool"]
        lines.append(f"{name} = session.data.{method}({target}{', ' if arguments else ''}{arguments})")
        lines.append(f"print({name}.rows)" if method == "aggregate" else f"print({name})")
    return "\n".join(lines) + "\n"


def _chain(node) -> list[str] | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id, *reversed(parts)]
    return None


def validate(code: str, api: dict) -> list[str]:
    """Problems with a cell; an empty list means it only calls existing session methods with arguments that bind.

    ``api`` maps dotted names such as ``session.data.aggregate`` to the real method."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"syntax error on line {error.lineno}: {error.msg}"]
    problems, assigned = [], {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    if "session" in assigned:
        problems.append("do not reassign `session`")
    calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            problems.append(f"{type(node).__name__} is not allowed in a generated cell (no imports, definitions or deletions)")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in assigned and node.id not in SAFE_BUILTINS and node.id != "session":
                problems.append(f"unknown name `{node.id}`")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                problems.append("private attributes are not allowed")
            chain = _chain(node)
            if chain and chain[0] == "session":
                dotted = ".".join(chain)
                if node.attr in FORBIDDEN_METHODS:
                    problems.append(f"`{dotted}` changes the session and must be written by the user")
                elif dotted not in api and not any(name.startswith(dotted + ".") for name in api):
                    problems.append(f"`{dotted}` does not exist in the installed SDK")
            elif node.attr not in VALUE_ATTRIBUTES:
                problems.append(f"attribute `.{node.attr}` is not available on a result")
        elif isinstance(node, ast.Call):
            chain = _chain(node.func)
            if chain and chain[0] == "session" and ".".join(chain) in api:
                calls += 1
                try:
                    inspect.signature(api[".".join(chain)]).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords if k.arg})
                except TypeError as error:
                    problems.append(f"{'.'.join(chain)}: {error}")
    if not calls and not problems:
        problems.append("the cell calls no session method")
    return list(dict.fromkeys(problems))


def execute(code: str, session, api: dict) -> dict:
    problems = validate(code, api)
    if problems:
        raise SessionError("BAD_REQUEST", "; ".join(problems[:5]))
    names = {"__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS}, "session": session}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "<atalla cell>", "exec"), names)   # validated above and approved by the user
    return {"names": {k: v for k, v in names.items() if not k.startswith("_") and k != "session"}, "output": printed.getvalue()}
