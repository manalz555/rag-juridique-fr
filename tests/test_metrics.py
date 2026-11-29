import math

import pytest

from rag_juridique.metrics import evaluate_run, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_recall_at_k():
    assert recall_at_k([1, 2, 3, 4], {2, 9}, 2) == 0.5
    assert recall_at_k([1, 2, 3, 4], {2, 4}, 4) == 1.0
    assert recall_at_k([1, 2], set(), 2) == 0.0


def test_precision_at_k():
    assert precision_at_k([1, 2, 3], {1, 3}, 2) == 0.5


def test_mrr_at_k():
    assert mrr_at_k([5, 6, 7], {7}, 10) == pytest.approx(1 / 3)
    assert mrr_at_k([5, 6, 7], {7}, 2) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([1, 2, 3], {1, 2}, 10) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert ndcg_at_k([9, 1, 3], {1, 2}, 10) == pytest.approx(expected)


def test_evaluate_run_averages_over_questions():
    m = evaluate_run([[1, 2], [3, 4]], [{1}, {9}], ks=(1, 2))
    assert m["R@1"] == 0.5
    assert m["MRR@10"] == 0.5
