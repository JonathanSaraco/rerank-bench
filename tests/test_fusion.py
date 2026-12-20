import pytest

from rerank_bench.fusion import rrf


def test_doc_in_both_lists_beats_doc_in_one():
    a = [("x", 9.0), ("y", 5.0)]
    b = [("z", 0.9), ("x", 0.5)]
    merged = rrf([a, b], k=60)
    assert merged[0][0] == "x"


def test_rrf_score_hand_computed():
    merged = dict(rrf([[("a", 1.0)], [("a", 1.0)]], k=60))
    assert merged["a"] == pytest.approx(2 / 61)


def test_top_n():
    a = [("a", 1), ("b", 1), ("c", 1)]
    assert len(rrf([a], top_n=2)) == 2
