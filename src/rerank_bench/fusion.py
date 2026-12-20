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
