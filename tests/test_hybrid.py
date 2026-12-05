import pytest
from rageval.hybrid import rrf


def test_rrf_doc_in_both_lists_wins():
    fused = rrf([["a", "b", "c"], ["b", "d", "a"]], k=60)
    assert fused[0][0] in {"a", "b"}
    assert fused[0][0] != "c"
    assert [d for d, _ in fused][-1] in {"c", "d"}


def test_rrf_score_value():
    fused = dict(rrf([["a"], ["a"]], k=60))
    assert fused["a"] == pytest.approx(2 / 61)


def test_rrf_preserves_single_ranking_order():
    fused = rrf([["x", "y", "z"]], k=60)
    assert [d for d, _ in fused] == ["x", "y", "z"]
