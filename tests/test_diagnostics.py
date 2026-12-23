import pytest

from rerank_bench.diagnostics import (
    auroc,
    bootstrap_auroc_ci,
    paired_bootstrap,
    sign_flip_p,
    strip_claim_prefix,
)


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


def test_paired_bootstrap_counts_and_direction():
    mean, lo, hi, up, down, tied = paired_bootstrap([0.1, 0.5, 0.5, 0.2], [0.4, 0.4, 0.5, 0.6])
    assert mean == pytest.approx(0.15)
    assert lo <= mean <= hi
    assert (up, down, tied) == (2, 1, 1)


def test_paired_bootstrap_uses_the_pairing():
    # Query difficulty varies a lot, but b beats a by exactly 0.1 on every query.
    a = [0.0, 0.3, 0.6, 0.9]
    mean, lo, hi, *_ = paired_bootstrap(a, [x + 0.1 for x in a], n_boot=200)
    assert (mean, lo, hi) == pytest.approx((0.1, 0.1, 0.1))


def test_paired_bootstrap_rejects_bad_input():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap([0.1, float("nan")], [0.1, 0.2])


def test_sign_flip_p():
    assert sign_flip_p([0.1, 0.2, 0.3]) == pytest.approx(2 / 8)  # only +++ and --- are as extreme
    assert sign_flip_p([0.1, -0.1]) == 1.0
    assert sign_flip_p([0.0, 0.0]) == 1.0
    with pytest.raises(ValueError):
        sign_flip_p([])


def test_sign_flip_p_with_many_claims():
    assert sign_flip_p([0.1] * 60) < 0.001
    assert sign_flip_p([0.1, -0.1] * 30) == 1.0
