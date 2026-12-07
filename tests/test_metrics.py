import math

import pytest

from statute.metrics import evaluate, mrr_at_k, ndcg_at_k, r_precision, recall_at_k


def test_recall_counts_share_of_gold_found():
    assert recall_at_k([1, 2, 3, 4], {2, 9}, 3) == 0.5
    assert recall_at_k([1, 2], set(), 2) == 0.0


def test_mrr_uses_first_relevant_rank_within_cutoff():
    assert mrr_at_k([5, 6, 7], {7}) == pytest.approx(1 / 3)
    assert mrr_at_k([5, 6, 7], {7}, k=2) == 0.0


def test_ndcg_is_one_for_perfect_ranking_and_lower_otherwise():
    assert ndcg_at_k([1, 2, 3], {1, 2}) == pytest.approx(1.0)
    worse = ndcg_at_k([3, 1, 2], {1, 2})
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert worse == pytest.approx(expected)


def test_r_precision_cuts_at_number_of_gold_articles():
    assert r_precision([1, 9, 2], {1, 2}) == 0.5


def test_evaluate_macro_averages_over_questions():
    runs = {1: [10, 11], 2: [20, 21]}
    golds = {1: {10}, 2: {99}}
    out = evaluate(runs, golds)
    assert out["R@5"] == 0.5
    assert out["MRR@10"] == 0.5
