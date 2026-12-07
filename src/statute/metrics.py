"""Ranking metrics for multi-answer retrieval (a question can need several articles)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr_at_k(ranked: Sequence[int], gold: set[int], k: int = 10) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[int], gold: set[int], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def r_precision(ranked: Sequence[int], gold: set[int]) -> float:
    r = len(gold)
    return len(set(ranked[:r]) & gold) / r if r else 0.0


def evaluate(runs: dict[int, list[int]], golds: dict[int, set[int]]) -> dict[str, float]:
    """Macro-average over questions. `runs` maps question id -> ranked article ids."""
    qids = list(golds)
    n = len(qids)
    out = {
        "R@5": sum(recall_at_k(runs[q], golds[q], 5) for q in qids) / n,
        "R@20": sum(recall_at_k(runs[q], golds[q], 20) for q in qids) / n,
        "R@100": sum(recall_at_k(runs[q], golds[q], 100) for q in qids) / n,
        "MRR@10": sum(mrr_at_k(runs[q], golds[q], 10) for q in qids) / n,
        "nDCG@10": sum(ndcg_at_k(runs[q], golds[q], 10) for q in qids) / n,
        "R-prec": sum(r_precision(runs[q], golds[q]) for q in qids) / n,
    }
    return {k: round(v, 4) for k, v in out.items()}
