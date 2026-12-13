"""Scrub diagnostics before they enter evidence: credentials, query strings, home and temp paths, token-shaped strings."""

from __future__ import annotations

import re

_URL = re.compile(r"(?P<scheme>https?://)(?P<auth>[^/@\s]+@)?(?P<host>[^/\s?#]+)(?P<path>[^\s?#]*)(?:\?[^\s]*)?(?:#[^\s]*)?")
_PATH = re.compile(r"(?:/home/[^/\s:'\"]+|/Users/[^/\s:'\"]+|/root|/media/[^/\s:'\"]+|/mnt/[^/\s:'\"]+|/tmp/[^\s:'\"]+|/var/folders/[^\s:'\"]+)(?:/[^\s:'\"]*)?")
_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})\b")
_UUID = re.compile(r"\b(?:GPU|MIG)-[0-9a-f]{8}-[0-9a-f-]{27}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


def sanitize(text: str, limit: int = 2000) -> str:
    text = _TOKEN.sub("<token>", str(text))
    text = _URL.sub(lambda m: f"{m['scheme']}{m['host']}{m['path']}", text)  # drops userinfo, query and fragment
    text = _PATH.sub("<path>", text)
    text = _UUID.sub("<uuid>", text)
    return text[-limit:]
