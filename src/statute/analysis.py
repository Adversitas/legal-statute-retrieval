"""Where each method wins: questions bucketed by how many of their words the gold articles share."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .metrics import recall_at_k
from .text import tokenize


def lexical_overlap(question: str, gold_texts: Sequence[str]) -> float:
    """Share of the question's content tokens that occur in at least one gold article."""
    q = set(tokenize(question))
    if not q:
        return 0.0
    vocab: set[str] = set()
    for t in gold_texts:
        vocab.update(tokenize(t))
    return len(q & vocab) / len(q)


def terciles(values: Mapping[int, float]) -> dict[int, str]:
    ordered = sorted(values, key=lambda q: values[q])
    n = len(ordered)
    out = {}
    for i, q in enumerate(ordered):
        out[q] = "low" if i < n / 3 else ("mid" if i < 2 * n / 3 else "high")
    return out


def recall_by_bucket(
    runs: Mapping[int, Sequence[int]],
    golds: Mapping[int, set[int]],
    buckets: Mapping[int, str],
    k: int = 20,
) -> dict[str, float]:
    sums: dict[str, list[float]] = {}
    for q, b in buckets.items():
        sums.setdefault(b, []).append(recall_at_k(runs[q], golds[q], k))
    return {b: round(sum(v) / len(v), 4) for b, v in sorted(sums.items())}
