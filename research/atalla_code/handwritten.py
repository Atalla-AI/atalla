"""Hand-written requests on the held-out schemas: everyday phrasing that the templates never produce. References are plain Python.

Written once, before any model was run on them; do not edit a request to make a model pass.
"""

from __future__ import annotations

from tasks import DOMAINS, group, tables, unique


def _cell(domain, key, column, how, ascending=False, before="", target=None, limit=None):
    group_by = "None" if key is None else repr([key])
    extra = (", descending=False" if ascending else "") + (f", limit={limit}" if limit else "")
    name = target or f'"{{{domain}}}"'
    return f'{before}r = session.data.aggregate({name}, group_by={group_by}, metrics={{"{column}": "{how}"}}{extra})\nprint(r.rows)\n'


def handwritten(seed: int = 7) -> list[dict]:
    data, out = tables(seed), []

    def add(domain, request, rows, key, column, how, *, ascending=False, before="", target=None, limit=None, joined=None, kind="plain"):
        reference = group(rows, key, column, how)
        reference.sort(key=lambda r: r[-1], reverse=not ascending)
        if limit:
            reference = reference[:limit]
        out.append({"id": f"hand-{len(out):03d}", "split": "handwritten", "domain": domain, "kind": kind, "request": request,
                    "tables": [domain] + ([joined] if joined else []), "reference": reference,
                    "ordered": None if key is None or len(reference) == 1 else ("asc" if ascending else "desc"),
                    "gold": _cell(domain, key, column, how, ascending, before, target, limit)})

    fleet, solar = data["fleet"], data["solar"]
    city = {d["depot"]: d["city"] for d in data["depots"]}
    country = {s["site"]: s["country"] for s in data["sites"]}
    fleet_city = [{**r, "city": city[r["depot"]]} for r in fleet]
    solar_country = [{**r, "country": country[r["site"]]} for r in solar]
    join_f = 'j = session.data.join("{fleet}", "{depots}", on="depot")\n'
    join_s = 'j = session.data.join("{solar}", "{sites}", on="site")\n'
    dedupe_f = 'u = session.data.deduplicate("{fleet}")\n'
    dedupe_s = 'u = session.data.deduplicate("{solar}")\n'

    def filtered(domain, column, op, value):
        literal = f'"{value}"' if isinstance(value, str) else value
        return f'f = session.data.filter("{{{domain}}}", column="{column}", op="{op}", value={literal})\n'

    add("fleet", "Which depot has driven the most kilometres altogether? Just the top one.", fleet, "depot", "km", "sum", limit=1)
    add("fleet", "how much fuel did the trucks burn in total", [r for r in fleet if r["vehicle"] == "truck"], None, "fuel_ml", "sum",
        before=filtered("fleet", "vehicle", "==", "truck"), target="f.id", kind="filter_cat")
    add("fleet", "I need the trip count per vehicle type, busiest type first.", fleet, "vehicle", "trip_id", "count")
    add("fleet", "Top 2 vehicle types by average distance, please.", fleet, "vehicle", "km", "mean", limit=2)
    add("fleet", "Some trips were logged twice. Ignoring the repeats, how far did we drive in total?", unique(fleet), None, "km", "sum",
        before=dedupe_f, target="u.id", kind="dedupe")
    add("fleet", "Total distance per city.", fleet_city, "city", "km", "sum", before=join_f, target="j.id", joined="depots", kind="join")
    add("fleet", "Of the long trips (over 250 km), how many did each depot make? Most first.", [r for r in fleet if r["km"] > 250], "depot",
        "trip_id", "count", before=filtered("fleet", "km", ">", 250), target="f.id", kind="filter_num")
    add("fleet", "What was our single longest trip, in km?", fleet, None, "km", "max")
    add("fleet", "Leaving bikes out, rank depots by fuel used.", [r for r in fleet if r["vehicle"] != "bike"], "depot", "fuel_ml", "sum",
        before=filtered("fleet", "vehicle", "!=", "bike"), target="f.id", kind="filter_cat")
    add("fleet", "Which day saw the least driving?", fleet, "day", "km", "sum", ascending=True, limit=1)
    add("fleet", "How many different vehicle types does each depot use? Highest first.", fleet, "depot", "vehicle", "nunique")
    add("fleet", "Average fuel per trip for each city, cheapest first.", fleet_city, "city", "fuel_ml", "mean", ascending=True,
        before=join_f, target="j.id", joined="depots", kind="join")
    add("solar", "Which site produced the most energy (watt hours)? Only the winner.", solar, "site", "watt_hours", "sum", limit=1)
    add("solar", "whats the hottest temperature we recorded", solar, None, "temp_c", "max")
    add("solar", "Energy by panel technology, biggest producer first.", solar, "panel", "watt_hours", "sum")
    add("solar", "For the thin-film panels only, give the mean output at each site, highest first.", [r for r in solar if r["panel"] == "thin"],
        "site", "watt_hours", "mean", before=filtered("solar", "panel", "==", "thin"), target="f.id", kind="filter_cat")
    add("solar", "How many readings were taken above 400 degrees?", [r for r in solar if r["temp_c"] > 400], None, "reading_id", "count",
        before=filtered("solar", "temp_c", ">", 400), target="f.id", kind="filter_num")
    add("solar", "The logger sometimes writes a line twice. How many unique readings does each panel type have?", unique(solar), "panel",
        "reading_id", "count", before=dedupe_s, target="u.id", kind="dedupe")
    add("solar", "Country-level energy totals, please.", solar_country, "country", "watt_hours", "sum", before=join_s, target="j.id",
        joined="sites", kind="join")
    add("solar", "Three best days for generation.", solar, "day", "watt_hours", "sum", limit=3)
    add("solar", "Coolest average temperature first, per site.", solar, "site", "temp_c", "mean", ascending=True)
    add("solar", "How many sites are reporting?", solar, None, "site", "nunique")
    add("solar", "Readings under 50 Wh: count them by site, most first.", [r for r in solar if r["watt_hours"] < 50], "site", "reading_id",
        "count", before=filtered("solar", "watt_hours", "<", 50), target="f.id", kind="filter_num")
    add("solar", "Everything except site s1: total output per panel, smallest first.", [r for r in solar if r["site"] != "s1"], "panel",
        "watt_hours", "sum", ascending=True, before=filtered("solar", "site", "!=", "s1"), target="f.id", kind="filter_cat")
    assert set(DOMAINS) >= {"fleet", "solar"}
    return out
