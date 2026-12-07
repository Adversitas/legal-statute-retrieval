"""Reciprocal rank fusion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def rrf(rankings: Sequence[Sequence[int]], k: int = 60, depth: int = 100) -> list[int]:
    """Fuse ranked lists: score(d) = sum 1 / (k + rank). Ties keep first-seen order."""
    scores: dict[int, float] = defaultdict(float)
    order: dict[int, int] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking[:depth], start=1):
            scores[doc] += 1.0 / (k + rank)
            order.setdefault(doc, len(order))
    return sorted(scores, key=lambda d: (-scores[d], order[d]))
