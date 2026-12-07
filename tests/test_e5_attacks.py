import numpy as np

from scripts.e5_attacks import auc, auc_ci


def test_auc_extremes_and_ties():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1, 1], [1, 1]) == 0.5


def test_auc_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, 40), rng.normal(0, 1, 40)
    lo, hi = auc_ci(pos, neg, np.random.default_rng(1), resamples=500)
    assert lo < auc(pos, neg) < hi
