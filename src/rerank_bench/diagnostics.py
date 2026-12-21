"""Helpers for the direct stance-classification diagnostic (no retrieval involved)."""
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
