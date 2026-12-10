"""Pattern-based detection and redaction of sensitive information.

Coverage is limited to the patterns in ``PATTERNS``. Names, postal addresses,
non-Latin identifiers and free-form secrets are NOT detected. This does not
anonymize data and must not be described as doing so.
"""

import hashlib
import hmac
import re

PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "API_KEY": re.compile(
        r"\b(?:sk|pk|ghp|gho|hf|AKIA|AIza)[-_]?[A-Za-z0-9_-]{16,}\b"
    ),
    "CREDIT_CARD": re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"),
    "US_SSN": re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])"),
    "IPV4": re.compile(
        r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])"
    ),
    "PHONE": re.compile(
        r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])"
        r"\d{3,4}[ .-]?\d{3,4}(?![\w-])"
    ),
}


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def find(text: str, kinds: list[str] | None = None) -> list[tuple[int, int, str]]:
    """Return non-overlapping ``(start, end, kind)`` candidates, in text order."""
    spans: list[tuple[int, int, str]] = []
    for kind, pattern in PATTERNS.items():
        if kinds and kind not in kinds:
            continue
        for match in pattern.finditer(text):
            if kind == "CREDIT_CARD" and not _luhn(re.sub(r"\D", "", match[0])):
                continue
            start, end = match.span()
            if not any(start < e and s < end for s, e, _ in spans):
                spans.append((start, end, kind))
    return sorted(spans)


class Redactor:
    """Replace candidates.

    ``mask`` writes ``[EMAIL]``; ``hash`` writes a keyed, non-reversible token;
    ``pseudonymize`` writes ``<EMAIL_1>`` and records originals in ``vault``.
    """

    def __init__(self, mode: str = "mask", key: bytes | None = None):
        if mode not in {"mask", "hash", "pseudonymize"}:
            raise ValueError(f"unknown redaction mode {mode!r}")
        if mode == "hash" and not key:
            raise ValueError("hash mode needs a secret key")
        self.mode, self.key = mode, key
        self.vault: dict[str, str] = {}
        self._tokens: dict[tuple[str, str], str] = {}

    def _token(self, kind: str, value: str) -> str:
        if self.mode == "mask":
            return f"[{kind}]"
        if self.mode == "hash":
            digest = hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()
            return f"[{kind}:{digest[:16]}]"
        token = self._tokens.get((kind, value))
        if token is None:
            token = f"<{kind}_{len(self._tokens) + 1}>"
            self._tokens[(kind, value)] = token
            self.vault[token] = value
        return token

    def redact(self, text: str, kinds: list[str] | None = None) -> str:
        pieces, last = [], 0
        for start, end, kind in find(text, kinds):
            pieces += [text[last:start], self._token(kind, text[start:end])]
            last = end
        pieces.append(text[last:])
        return "".join(pieces)


def restore(text: str, vault: dict[str, str]) -> str:
    """Reverse ``pseudonymize`` redaction using its vault."""
    for token, value in vault.items():
        text = text.replace(token, value)
    return text
