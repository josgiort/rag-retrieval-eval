import pytest
from rageval.metrics import recall_at_k, precision_at_k, reciprocal_rank, evaluate


def test_recall():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z"}, k=3) == pytest.approx(2 / 3)


def test_precision():
    assert precision_at_k(["a", "b", "c", "d", "e"], {"a", "e"}, k=5) == pytest.approx(0.4)


def test_mrr_first_hit_rank_3():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_mrr_no_hit():
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_evaluate_skips_queries_without_relevant():
    res = {"q1": ["a", "b"], "q2": ["x"]}
    qrels = {"q1": {"a"}, "q2": set()}
    out = evaluate(res, qrels, k=2)
    assert out["n_queries"] == 1
    assert out["mrr"] == 1.0
