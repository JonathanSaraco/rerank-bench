"""Hybrid retrieval: merge several ranked lists with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations


def rrf(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
    top_n: int | None = None,
) -> list[tuple[str, float]]:
    """Each doc scores sum(1 / (k + rank)) over the lists it appears in (rank starts at 1).

    RRF uses ranks only, so BM25 and cosine scores (different scales) combine cleanly.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    merged = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return merged if top_n is None else merged[:top_n]


def _standardize(scores: dict[str, float]) -> dict[str, float]:
    mean = sum(scores.values()) / len(scores)
    std = (sum((s - mean) ** 2 for s in scores.values()) / len(scores)) ** 0.5
    return {d: (s - mean) / std if std > 0 else 0.0 for d, s in scores.items()}


def blend(
    a: list[tuple[str, float]], b: list[tuple[str, float]], weight_b: float
) -> list[tuple[str, float]]:
    """Weighted average of two scorings of the SAME candidates: (1 - weight_b) * a + weight_b * b.

    Each scoring is standardized first (mean 0, spread 1 within this query), because a MiniLM
    logit and an NLI probability difference are on unrelated scales. Unlike rrf, this keeps how
    far apart the scores are, not just their order.
    """
    if not 0 <= weight_b <= 1:
        raise ValueError("weight_b must be between 0 and 1.")
    sa, sb = dict(a), dict(b)
    if sa.keys() != sb.keys():
        raise ValueError("Both scorings must cover the same candidates.")
    if not sa:
        return []
    za, zb = _standardize(sa), _standardize(sb)
    mixed = {d: (1 - weight_b) * za[d] + weight_b * zb[d] for d in sa}
    return sorted(mixed.items(), key=lambda x: (-x[1], x[0]))
