import pytest

from rerank_bench.diagnostics import auroc, bootstrap_auroc_ci, strip_claim_prefix


def test_auroc_perfect_backwards_and_ties():
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_auroc_hand_computed():
    # pairs: .9>.5, .9>.1, .4<.5, .4>.1  -> 3/4
    assert auroc([0.9, 0.4], [0.5, 0.1]) == pytest.approx(0.75)


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        auroc([], [0.1])


def test_bootstrap_ci_brackets_point_estimate_and_is_deterministic():
    pos = [0.9, 0.8, 0.7, 0.4, 0.6, 0.95]
    neg = [0.5, 0.1, 0.3, 0.65, 0.2, 0.15]
    lo, hi = bootstrap_auroc_ci(pos, neg, n_boot=500)
    assert lo <= auroc(pos, neg) <= hi
    assert (lo, hi) == bootstrap_auroc_ci(pos, neg, n_boot=500)


def test_strip_claim_prefix():
    assert strip_claim_prefix("Abortion should be illegal. It ends a life.", "Abortion should be illegal") == "It ends a life."
    assert strip_claim_prefix("No prefix here.", "Abortion should be illegal") == "No prefix here."
