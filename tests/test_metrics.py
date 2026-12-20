import math

import pytest

from rerank_bench.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k


def test_recall_basic():
    ranked = ["d1", "d2", "d3"]
    qrels = {"d3": 1}
    assert recall_at_k(ranked, qrels, k=2) == 0.0
    assert recall_at_k(ranked, qrels, k=3) == 1.0


def test_recall_multiple_relevant():
    ranked = ["a", "b", "c", "d"]
    qrels = {"a": 1, "c": 1, "z": 1, "x": 0}  # x has grade 0: not relevant
    assert recall_at_k(ranked, qrels, k=3) == pytest.approx(2 / 3)


def test_recall_no_relevant_docs():
    assert recall_at_k(["a"], {"a": 0}, k=1) == 0.0


def test_mrr():
    qrels = {"c": 1}
    assert mrr_at_k(["a", "b", "c"], qrels, k=10) == pytest.approx(1 / 3)
    assert mrr_at_k(["a", "b", "c"], qrels, k=2) == 0.0  # outside cutoff
    assert mrr_at_k(["c", "a"], qrels, k=10) == 1.0


def test_ndcg_perfect_ranking_is_one():
    qrels = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], qrels, k=10) == pytest.approx(1.0)


def test_ndcg_hand_computed():
    # One relevant doc (grade 1) at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, k=10) == pytest.approx(0.5)


def test_ndcg_graded_misordered():
    qrels = {"a": 2, "b": 1}
    dcg = 1 / math.log2(2) + 2 / math.log2(3)   # b first, then a
    idcg = 2 / math.log2(2) + 1 / math.log2(3)  # a first, then b
    assert ndcg_at_k(["b", "a"], qrels, k=10) == pytest.approx(dcg / idcg)


def test_ndcg_respects_cutoff():
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}, k=2) == 0.0


def test_evaluate_averages_and_penalizes_missing_queries():
    all_qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": ["a"]}  # q2 missing -> scores 0
    out = evaluate(run, all_qrels, ks_recall=(1,), k_ndcg=10, k_mrr=10)
    assert out["recall@1"] == pytest.approx(0.5)
    assert out["ndcg@10"] == pytest.approx(0.5)
    assert out["mrr@10"] == pytest.approx(0.5)
