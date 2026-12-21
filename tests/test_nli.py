from types import SimpleNamespace

import numpy as np
import pytest

from rerank_bench.nli import NliReranker, label_indices


def test_label_indices_reads_names_not_positions():
    assert label_indices({0: "contradiction", 1: "entailment", 2: "neutral"}) == (0, 1)
    assert label_indices({"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}) == (2, 0)


def test_label_indices_rejects_unknown_labels():
    with pytest.raises(ValueError):
        label_indices({0: "a", 1: "b", 2: "c"})


class StubModel:
    config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})

    def predict(self, pairs, **kwargs):
        # doc "yes" entails the claim, doc "no" contradicts it, doc "meh" is neutral
        table = {
            "yes": [0.05, 0.90, 0.05],
            "no": [0.90, 0.05, 0.05],
            "meh": [0.10, 0.10, 0.80],
        }
        return np.array([table[text] for text, _ in pairs])


CANDS = [("a", "meh"), ("b", "no"), ("c", "yes")]


def test_pro_ranks_by_entailment():
    r = NliReranker(model=StubModel())
    assert [d for d, _ in r.rerank("claim", "pro", CANDS)][0] == "c"


def test_con_ranks_by_contradiction():
    r = NliReranker(model=StubModel())
    assert [d for d, _ in r.rerank("claim", "con", CANDS)][0] == "b"


def test_bad_side_and_empty():
    r = NliReranker(model=StubModel())
    assert r.rerank("claim", "pro", []) == []
    with pytest.raises(ValueError):
        r.rerank("claim", "maybe", CANDS)


def test_score_stance_is_entail_minus_contra():
    r = NliReranker(model=StubModel())
    scores = r.score_stance("claim", ["yes", "no", "meh"])
    assert scores == pytest.approx([0.85, -0.85, 0.0])
    assert len(r.score_stance("claim", [])) == 0
