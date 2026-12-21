"""Ranking metrics.

Conventions:
- `ranked`: list of doc ids, best first.
- `qrels`: {doc_id: relevance_grade} for ONE query. Grade > 0 means relevant.
- A `run` is {query_id: ranked list of doc ids}; `all_qrels` is {query_id: qrels}.
"""
from __future__ import annotations

import math
from statistics import mean


def _relevant_set(qrels: dict[str, int]) -> set[str]:
    return {doc_id for doc_id, rel in qrels.items() if rel > 0}


def recall_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    """Fraction of relevant docs that appear in the top k."""
    relevant = _relevant_set(qrels)
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    """Reciprocal rank of the first relevant doc in the top k (0 if none)."""
    relevant = _relevant_set(qrels)
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def dcg_at_k(gains: list[float], k: int) -> float:
    """DCG with linear gain: sum(gain_i / log2(i + 1)), i starting at 1."""
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(ranked: list[str], qrels: dict[str, int], k: int = 10) -> float:
    """nDCG@k with graded relevance (same convention as trec_eval)."""
    gains = [max(qrels.get(d, 0), 0) for d in ranked]
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(gains, k) / idcg


def evaluate(
    run: dict[str, list[str]],
    all_qrels: dict[str, dict[str, int]],
    ks_recall: tuple[int, ...] = (10, 100),
    k_ndcg: int = 10,
    k_mrr: int = 10,
) -> dict[str, float]:
    """Average each metric over all queries that have qrels.

    Queries missing from `run` score 0 (they count against you).
    """
    query_ids = list(all_qrels)
    results: dict[str, list[float]] = {f"recall@{k}": [] for k in ks_recall}
    results[f"ndcg@{k_ndcg}"] = []
    results[f"mrr@{k_mrr}"] = []

    for qid in query_ids:
        ranked = run.get(qid, [])
        qrels = all_qrels[qid]
        for k in ks_recall:
            results[f"recall@{k}"].append(recall_at_k(ranked, qrels, k))
        results[f"ndcg@{k_ndcg}"].append(ndcg_at_k(ranked, qrels, k_ndcg))
        results[f"mrr@{k_mrr}"].append(mrr_at_k(ranked, qrels, k_mrr))

    return {name: mean(vals) if vals else 0.0 for name, vals in results.items()}

def wrong_side_rate_at_k(ranked: list[str], wrong_side: set[str], k: int = 10) -> float:
    """Fraction of the top k that argue the OPPOSITE stance to the query.

    A stance-blind retriever should hover near 0.5 on a balanced pro/con corpus.
    """
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if d in wrong_side) / len(top)


def mean_wrong_side_rate(
    run: dict[str, list[str]], wrong_side: dict[str, set[str]], k: int = 10
) -> float:
    """Average wrong_side_rate_at_k over all queries in `wrong_side`."""
    vals = [wrong_side_rate_at_k(run.get(q, []), ws, k) for q, ws in wrong_side.items()]
    return mean(vals) if vals else 0.0