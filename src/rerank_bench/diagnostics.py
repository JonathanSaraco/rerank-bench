"""Statistical helpers: AUROC for the stance diagnostic, paired bootstrap for comparing configs."""
from __future__ import annotations

import numpy as np


def auroc(pos_scores, neg_scores) -> float:
    """Probability that a random positive outscores a random negative (ties count half).

    0.5 = chance, 1.0 = perfect, 0.0 = perfectly backwards.
    """
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Need at least one positive and one negative score.")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def bootstrap_auroc_ci(
    pos_scores, neg_scores, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for AUROC, resampling positives and negatives separately."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    rng = np.random.default_rng(seed)
    stats = [
        auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)
    ]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def strip_claim_prefix(doc_text: str, claim: str) -> str:
    """Remove the leading "<claim>. " that build_stance_dataset adds when include_conclusion=True."""
    prefix = f"{claim}. "
    return doc_text[len(prefix):] if doc_text.startswith(prefix) else doc_text


def paired_bootstrap(
    a, b, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float, int, int, int]:
    """Bootstrap the mean of (b - a), where a[i] and b[i] are scores for the same query.

    Resampling queries (not a and b separately) keeps the pairing, so differences in query
    difficulty cancel out. Returns (mean_diff, ci_low, ci_high, n_better, n_worse, n_tied),
    with better/worse from b's point of view.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a) == 0:
        raise ValueError("Need two non-empty 1-D score lists of the same length.")
    diff = b - a
    if not np.isfinite(diff).all():
        raise ValueError("Scores contain missing values: do both configs cover the same queries?")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(diff, len(diff)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (
        float(diff.mean()), float(lo), float(hi),
        int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum()),
    )


def sign_flip_p(values, n_random: int = 100_000, seed: int = 0) -> float:
    """Two-sided sign-flip test that the mean of `values` is zero.

    One value per claim. If a system cannot tell the sides apart, each value is as likely to be
    positive as negative, so compare the observed mean with other assignments of signs: every one
    of them up to 20 claims, a random sample beyond that. With n claims the smallest possible p is
    2 / 2**n, so few claims means limited evidence.
    """
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        raise ValueError("Need at least one value.")
    if len(v) <= 20:
        signs = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
        return float((np.abs((signs * v).mean(axis=1)) >= abs(v.mean()) - 1e-12).mean())
    signs = np.random.default_rng(seed).choice([-1, 1], size=(n_random, len(v)))
    extreme = (np.abs((signs * v).mean(axis=1)) >= abs(v.mean()) - 1e-12).sum()
    return float((extreme + 1) / (n_random + 1))  # +1: a sampled p is never exactly 0
