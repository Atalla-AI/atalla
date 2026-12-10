"""Near-duplicate and embedding similarity.

``near_pairs`` is LEXICAL (word-shingle Jaccard found with MinHash LSH). It is
not semantic. ``embedding_pairs`` compares vectors that you provide.
"""

import hashlib
import math
import random
import re

from ..exceptions import ExecutionError

MAX_ROWS = 200_000
_PRIME = (1 << 61) - 1


def _shingles(text: str, size: int) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    if not words:
        return set()
    grams = (" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1)))
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


def near_pairs(texts: list[str | None], threshold: float = 0.8, size: int = 3,
               permutations: int = 64, bands: int = 16) -> list[tuple[int, int, float]]:
    """Candidate pairs from LSH, each verified by exact Jaccard similarity.

    LSH can miss pairs, mostly near the threshold; it never reports a pair below it.
    """
    if len(texts) > MAX_ROWS:
        raise ExecutionError(f"near-duplicate search is limited to {MAX_ROWS} rows")
    rng = random.Random(1234)
    coefficients = [(rng.randrange(1, _PRIME), rng.randrange(_PRIME)) for _ in range(permutations)]
    rows = permutations // bands
    sets = [_shingles(t or "", size) for t in texts]
    buckets: dict[tuple, list[int]] = {}
    pairs: dict[tuple[int, int], float] = {}
    for index, shingles in enumerate(sets):
        if not shingles:
            continue
        signature = [min((a * s + b) % _PRIME for s in shingles) for a, b in coefficients]
        candidates = set()
        for band in range(bands):
            key = (band, *signature[band * rows:(band + 1) * rows])
            bucket = buckets.setdefault(key, [])
            candidates.update(bucket[:200])
            bucket.append(index)
        for other in candidates:
            score = len(shingles & sets[other]) / len(shingles | sets[other])
            if score >= threshold:
                pairs[(other, index)] = score
    return sorted((a, b, s) for (a, b), s in pairs.items())


def embedding_pairs(vectors: list[list[float]], threshold: float = 0.95,
                    max_rows: int = 5_000) -> list[tuple[int, int, float]]:
    """Brute-force cosine similarity on CPU (quadratic, hence the row limit)."""
    if len(vectors) > max_rows:
        raise ExecutionError(
            f"CPU embedding comparison is limited to {max_rows} rows; see the cuVS notebook"
        )
    unit = []
    for vector in vectors:
        norm = math.sqrt(sum(x * x for x in vector or []))
        unit.append([x / norm for x in vector] if norm else None)
    if len({len(v) for v in unit if v}) > 1:
        raise ExecutionError("embeddings have different dimensions")
    return [
        (i, j, score)
        for i, a in enumerate(unit) if a
        for j in range(i + 1, len(unit)) if unit[j]
        if (score := math.fsum(x * y for x, y in zip(a, unit[j]))) >= threshold
    ]
