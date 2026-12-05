import numpy as np
from rageval.stats import bootstrap_ci, paired_bootstrap_diff


def test_ci_contains_mean():
    x = np.array([0.0, 1.0] * 50)
    lo, hi = bootstrap_ci(x)
    assert lo <= x.mean() <= hi


def test_paired_diff_clearly_positive():
    a = np.ones(100)
    b = np.zeros(100)
    out = paired_bootstrap_diff(a, b)
    assert out["ci_low"] > 0.9


def test_paired_diff_identical_is_zero():
    a = np.random.default_rng(1).random(100)
    out = paired_bootstrap_diff(a, a)
    assert out["mean_diff"] == 0.0 and out["ci_low"] == 0.0 and out["ci_high"] == 0.0
