import pytest

from rerank_bench.fusion import blend

REL = [("a", 9.0), ("b", 8.0), ("c", -7.0)]      # a, b on topic
STANCE = [("c", 0.9), ("b", 0.8), ("a", -0.9)]   # b, c on the right side


def _ids(ranked):
    return [d for d, _ in ranked]


def test_endpoints_reproduce_each_input():
    assert _ids(blend(REL, STANCE, 0.0)) == ["a", "b", "c"]
    assert _ids(blend(REL, STANCE, 1.0)) == ["c", "b", "a"]


def test_doc_good_on_both_wins():
    assert _ids(blend(REL, STANCE, 0.5))[0] == "b"


def test_scale_does_not_matter():
    scaled = [(d, s * 1000 + 5) for d, s in REL]
    assert _ids(blend(scaled, STANCE, 0.4)) == _ids(blend(REL, STANCE, 0.4))


def test_constant_scores_and_bad_input():
    assert _ids(blend([(d, 1.0) for d, _ in REL], STANCE, 0.5)) == ["c", "b", "a"]
    assert blend([], [], 0.5) == []
    with pytest.raises(ValueError):
        blend(REL, STANCE[:2], 0.5)
    with pytest.raises(ValueError):
        blend(REL, STANCE, 1.5)
