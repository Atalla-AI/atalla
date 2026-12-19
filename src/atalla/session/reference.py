"""Look up the session API of the *installed* SDK: names, signatures and docstrings, ranked by shared words.

It reads the running code, so it cannot describe a method this version does not have. It is a lexical search over a few dozen symbols, not an
embedding index.
"""

from __future__ import annotations

import inspect
import math
import re

from .. import __version__
from .client import api_surface
from .protocol import CODES


def _words(text: str) -> list[str]:
    return [w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower().replace("_", " ")) if len(w) > 2]


def entries() -> list[dict]:
    found = [{"name": name, "signature": str(inspect.signature(method)), "doc": inspect.getdoc(method) or ""}
             for name, method in sorted(api_surface(None).items())]
    found.append({"name": "SessionError.code", "signature": "", "doc": "Typed error codes: " + ", ".join(CODES)})
    return found


def search(query: str, top_k: int = 3) -> dict:
    documents = entries()
    bags = [set(_words(f"{d['name']} {d['signature']} {d['doc']}")) for d in documents]
    asked = set(_words(query[:300]))
    weight = {w: math.log(1 + len(bags) / (1 + sum(w in bag for bag in bags))) for w in asked}
    scored = sorted(((sum(weight[w] for w in asked & bag), index) for index, bag in enumerate(bags)), key=lambda x: (-x[0], x[1]))
    return {"sdk": __version__, "hits": [documents[i] for score, i in scored[:max(1, min(int(top_k), 8))] if score > 0]}
