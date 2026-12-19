"""Questions about GPU-resident objects, answered from measured results.

The model never sees a table. It sees a catalogue (names, columns, row counts), picks typed operations, the data worker runs them on the GPU and
the model writes an answer from the small results. Every argument is validated against the real schema; anything else is refused and reported.
"""

from __future__ import annotations

import json
import re
import uuid

from . import codegen
from .briefing import briefing
from .data_ops import AGGREGATIONS, COMPARISONS
from .protocol import SessionError

TOOLS = ("aggregate", "profile", "filter", "deduplicate", "search", "sample", "predict")
MAX_CALLS = 3
MAX_RESULT_CHARS = 6000
MAX_CATALOGUE_CHARS = 6000
MAX_CATALOGUE = 32
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def catalogue(objects: list[dict], selected: list[str], question: str = "") -> list[dict]:
    """Metadata only; `selected` narrows it to those objects plus every index and classifier.

    When the catalogue is too big for the context, objects named in the question come first, then the newest.
    """
    chosen = [o for o in objects if not selected or o["id"] in selected or o["kind"] != "frame"]
    entries = [{"id": o["id"], "name": o["name"], "kind": o["kind"], "rows": o["rows"], "columns": o["columns"],
                **({"about": o["info"]} if o["info"] else {})} for o in chosen]
    named = {i for i, e in enumerate(entries) if re.search(rf"(?<![\w]){re.escape(e['name'])}(?![\w])", question, re.I)}
    keep, size = [], 0
    for i in sorted(range(len(entries)), key=lambda i: (i not in named, -i)):
        size += len(json.dumps(entries[i], default=str))
        if keep and (size > MAX_CATALOGUE_CHARS or len(keep) >= MAX_CATALOGUE):
            break
        keep.append(i)
    return [entries[i] for i in sorted(keep)]


def plan_schema(objects: list[dict]) -> dict:
    columns = sorted({c for o in objects for c in o["columns"]})
    keys = columns + [f"{c}:{part}" for c in columns for part in ("day", "month")]
    name = {"type": "string", "enum": columns or ["-"]}
    return {"type": "object", "additionalProperties": False, "required": ["calls"], "properties": {"calls": {
        "type": "array", "maxItems": MAX_CALLS, "items": {
            "type": "object", "additionalProperties": False, "required": ["tool", "object"], "properties": {
                "tool": {"type": "string", "enum": list(TOOLS)}, "object": {"type": "string", "enum": [o["id"] for o in objects]},
                "group_by": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": keys or ["-"]}},
                "metric_column": name, "agg": {"type": "string", "enum": list(AGGREGATIONS)}, "column": name,
                "op": {"type": "string", "enum": list(COMPARISONS)}, "value": {"type": "string", "maxLength": 200},
                "query": {"type": "string", "maxLength": 300}, "limit": {"type": "integer"}, "descending": {"type": "boolean"}}}}}}


PLAN_PROMPT = """You plan GPU data operations for the user's question. Reply with JSON {"calls": [...]} using at most 3 calls, only when data is needed.
Questions about the model, the GPU, the libraries or what has been done in this session need no calls: reply {"calls": []}.
Tools: aggregate (group_by, metric_column, agg, descending, limit) for totals, rankings and time series; profile for row counts, duplicates and
missing values; filter (column, op, value); deduplicate; search (query) on an object of kind index; predict (query) on a classifier; sample.
Rules: use only the listed object ids and columns. To compare raw and cleaned data make one call on each. A question asking which value of a column is highest or lowest always needs group_by on that column.
For totals and rankings use the de-duplicated table with all its rows (not the raw one, not an already summarised one) unless asked otherwise. Use group_by "column:day" for daily figures.
Examples:
{"calls":[{"tool":"aggregate","object":"d1-2","group_by":["region"],"metric_column":"revenue_cents","agg":"sum","descending":true}]}
{"calls":[{"tool":"profile","object":"d1-1"},{"tool":"profile","object":"d1-2"}]}
{"calls":[{"tool":"search","object":"d1-4","query":"parcel is late"}]}
Objects:
"""

ANSWER_PROMPT = """You are Atalla, a data engineering assistant. Answer using ONLY the measured tool results and the session facts below.
Cite tool results as [T1], [T2]; session facts need no citation.
Name the object each figure comes from.
Copy numbers exactly as given: do not convert units, round or compute new totals. If neither answers the question, say what is missing.
Keep it short and write plain text without Markdown."""


def normalise(call: dict, objects: dict) -> dict:
    """{"tool","object","args"} for the data worker, or SessionError. Nothing the model wrote reaches the worker unchecked."""
    tool, target = call.get("tool"), objects.get(call.get("object"))
    if tool not in TOOLS or target is None:
        raise SessionError("BAD_REQUEST", f"unknown tool or object: {tool!r} {call.get('object')!r}")
    kind = {"search": "index", "predict": "classifier"}.get(tool, "frame")
    if target["kind"] != kind:
        raise SessionError("BAD_REQUEST", f"{tool} needs a {kind}; {target['id']} is a {target['kind']}")

    def column(value):
        if str(value).partition(":")[0] not in target["columns"]:
            raise SessionError("BAD_REQUEST", f"{target['name']} has no column {value!r}")
        return str(value)

    args: dict = {}
    if tool == "aggregate":
        metric = column(call.get("metric_column"))
        function = call.get("agg") or "sum"
        if function not in AGGREGATIONS:
            raise SessionError("BAD_REQUEST", f"unknown aggregation {function!r}")
        args = {"group_by": [column(g) for g in call.get("group_by") or []], "metrics": {metric: function},
                "descending": bool(call.get("descending", True))}
        if call.get("limit"):
            args["limit"] = max(1, min(int(call["limit"]), 100))
    elif tool == "filter":
        operator = call.get("op")
        if operator not in COMPARISONS:
            raise SessionError("BAD_REQUEST", f"unknown comparison {operator!r}")
        args = {"column": column(call.get("column")), "op": operator}
        if operator not in ("isnull", "notnull"):
            args["value"] = [v.strip() for v in str(call.get("value", "")).split(",")] if operator == "in" else str(call.get("value", ""))
    elif tool == "search":
        args = {"query": str(call.get("query") or call.get("value") or "")[:300]}
        if not args["query"]:
            raise SessionError("BAD_REQUEST", "search needs a query")
    elif tool == "predict":
        args = {"texts": [str(call.get("query") or call.get("value") or "")[:300]]}
    elif tool == "sample":
        args = {"n": max(1, min(int(call.get("limit") or 5), 10))}
    return {"tool": tool, "object": target["id"], "args": args}


def run_call(supervisor, call: dict, keep: bool) -> dict:
    """One validated call on the GPU worker. Derived objects made only to read a figure are released again unless ``keep``."""
    tool, params = call["tool"], {"object": call["object"], **call["args"]}
    answer = supervisor.data_call(tool, params)
    if "result" in answer:
        return {"data": answer["result"]}
    made = answer["object"]
    result = {"rows": made["rows"]}
    if "rows" in answer:
        result["data"] = answer["rows"]
    if keep:
        result["object"] = made["id"]
    else:
        supervisor.data_call("release", {"object": made["id"]})
    return result


def unverified_numbers(answer: str, results: list[dict], question: str) -> list[str]:
    """Figures of three or more digits in the answer that appear in no tool result and not in the question."""
    def numbers(text):
        found = set()
        for match in NUMBER.findall(text):
            value = match.replace(",", "").rstrip(".")
            found.add(value[:-2] if value.endswith(".0") else value)
            found.add(value.lstrip("-"))
        return found

    known = numbers(json.dumps(results, default=str)) | numbers(question)
    cited = re.sub(r"\[T\d+\]", "", answer)
    return sorted({m.replace(",", "") for m in NUMBER.findall(cited)
                   if len(re.sub(r"\D", "", m)) >= 3 and m.replace(",", "").rstrip(".").removesuffix(".0").lstrip("-") not in known})


def _facts(supervisor) -> str:
    status = supervisor.status()
    model_id = (status.get("model") or {}).get("model_id") or "the loaded model"
    return briefing(status, supervisor.data_state()["objects"], model_id)


def _objects(supervisor, selected: list[str], question: str) -> list[dict]:
    objects = catalogue(supervisor.data_state()["objects"], selected, question)
    if not objects:
        raise SessionError("NOT_READY", "load a dataset first")
    return objects


def ask(supervisor, question: str, selected: list[str], request_id: str, emit) -> dict:
    if not question.strip() or len(question) > 2000:
        raise SessionError("BAD_REQUEST", "ask a question of at most 2000 characters")
    objects = _objects(supervisor, selected, question)
    by_id = {o["id"]: o for o in objects}
    emit({"type": "status", "text": "planning"})
    planned = supervisor.structured([{"role": "system", "content": PLAN_PROMPT + json.dumps(objects)}, {"role": "user", "content": question}],
                                    plan_schema(objects), 500, f"{request_id}-plan")
    calls, results, refused = [], [], []
    for proposal in (planned.get("calls") or [])[:MAX_CALLS]:
        try:
            call = normalise(proposal, by_id)
            outcome = run_call(supervisor, call, keep=False)
        except SessionError as error:
            refused.append({"call": proposal, "reason": error.message})
            continue
        calls.append(call)
        source = by_id[call["object"]]
        results.append({"tool_id": f"T{len(results) + 1}", "tool": call["tool"], "object": call["object"], "object_name": source["name"],
                        "args": call["args"], **outcome})
        emit({"type": "tool", "result": results[-1]})
    evidence = json.dumps(results, default=str)[:MAX_RESULT_CHARS]
    emit({"type": "status", "text": "answering"})
    facts = _facts(supervisor)
    reply = supervisor.generate(
        [{"role": "system", "content": ANSWER_PROMPT},
         {"role": "user", "content": f"{facts}\n\nQuestion: {question}\nTool results: {evidence}" + (f"\nRefused calls: {json.dumps(refused)[:600]}" if refused else "")}],
        600, 0.0, request_id, on_text=lambda text: emit({"type": "delta", "text": text}))
    return {"question": question, "answer": reply["text"], "finish_reason": reply["finish_reason"], "calls": calls, "results": results,
            "refused": refused, "unverified_numbers": unverified_numbers(reply["text"], [*results, {"session_facts": facts}], question),
            "code": codegen.render(calls, re.sub(r"\W", "", request_id)[-6:] or uuid.uuid4().hex[:6]) if calls else "",
            "timing": {k: reply[k] for k in ("ttft_s", "total_s")}, "provenance": reply["provenance"]}


def apply(supervisor, calls: list[dict]) -> dict:
    """Run calls the user approved (from an earlier answer), keeping the derived objects. Validated again against the live schema."""
    if not 1 <= len(calls) <= MAX_CALLS:
        raise SessionError("BAD_REQUEST", f"apply takes 1 to {MAX_CALLS} calls")
    objects = {o["id"]: o for o in supervisor.data_state()["objects"]}
    results = []
    for call in calls:
        args = call.get("args") or {}
        metric = next(iter((args.get("metrics") or {}).items()), (None, None))
        flat = {"tool": call.get("tool"), "object": call.get("object"), "group_by": args.get("group_by"), "metric_column": metric[0],
                "agg": metric[1], "descending": args.get("descending", True), "limit": args.get("limit") or args.get("n"),
                "column": args.get("column"), "op": args.get("op"),
                "value": ",".join(args["value"]) if isinstance(args.get("value"), list) else args.get("value"),
                "query": args.get("query") or next(iter(args.get("texts") or []), None)}
        checked = normalise(flat, objects)
        results.append({**checked, **run_call(supervisor, checked, keep=True)})
    return {"results": results}


API_HELP = """Available in the notebook (nothing else; no imports):
session.data.aggregate(object_id, group_by=["col" or "col:day"], metrics={"column": "sum|mean|min|max|count|nunique"}, descending=True, limit=200) -> .rows, .id
session.data.filter(object_id, column="c", op="==|!=|>|>=|<|<=|in|contains|isnull|notnull", value=...) -> .id, .info
session.data.deduplicate(object_id, subset=["col"]) -> .id     session.data.join(left_id, right_id, on="col", how="inner|left") -> .id
session.data.profile(object_id) -> dict    session.data.search(index_id, query="text", top_k=3) -> dict    session.objects() -> list
A derived result's .id can be passed to the next call."""

# Added to the cell-writing prompt only. Measured in research/atalla_code before and after.
CELL_HELP = """Use only the steps the request needs. aggregate has no filter, join or dedupe argument. Always print the final .rows.
Examples (made-up data; use the ids and columns listed under Objects):
Request: Average amount for each city, lowest first.
```python
r = session.data.aggregate("d9-1", group_by=["city"], metrics={"amount": "mean"}, descending=False)
print(r.rows)
```
Request: What is the total amount?
```python
r = session.data.aggregate("d9-1", metrics={"amount": "sum"})
print(r.rows)
```
Request: How many orders per item, counting only amounts above 20?
```python
f = session.data.filter("d9-1", column="amount", op=">", value=20)
r = session.data.aggregate(f.id, group_by=["item"], metrics={"order_id": "count"})
print(r.rows)
```
Request: Total amount per country, ignoring exact duplicate rows. City countries are in d9-2.
```python
u = session.data.deduplicate("d9-1")
j = session.data.join(u.id, "d9-2", on="city")
r = session.data.aggregate(j.id, group_by=["country"], metrics={"amount": "sum"})
print(r.rows)
```"""


def propose(supervisor, question: str, selected: list[str], request_id: str) -> dict:
    """A model-written cell, checked against the installed API (up to three attempts). It is returned for review, never run here."""
    from .client import api_surface

    objects = _objects(supervisor, selected, question)
    api = api_surface(None)
    messages = [{"role": "system", "content": f"Write one short Python cell for the request. Reply with a single ```python block.\n{API_HELP}\n{CELL_HELP}\n"
                                              f"Objects: {json.dumps(objects)}"},
                {"role": "user", "content": question[:2000]}]
    attempts = []
    for attempt in range(1, 4):
        reply = supervisor.generate(messages, 600, 0.0, f"{request_id}-{attempt}")
        block = re.search(r"```(?:python)?\s*\n(.*?)```", reply["text"], re.S)
        code = (block.group(1) if block else reply["text"]).strip() + "\n"
        problems = codegen.validate(code, api)
        attempts.append({"attempt": attempt, "problems": problems})
        if not problems:
            break
        messages += [{"role": "assistant", "content": reply["text"]},
                     {"role": "user", "content": "That cell is invalid: " + "; ".join(problems[:5]) + ". Send a corrected cell."}]
    return {"code": code, "valid": not problems, "problems": problems, "attempts": attempts}
