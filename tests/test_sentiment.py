from types import SimpleNamespace

import numpy as np
import pytest

from rerank_bench.sentiment import SentimentReranker


class StubModel:
    config = SimpleNamespace(id2label={0: "positive", 1: "negative", 2: "neutral"})

    def predict(self, inputs, **kwargs):
        logits = {"gain": [4.0, 0.0, 0.0], "loss": [0.0, 4.0, 0.0], "flat": [0.0, 0.0, 4.0]}
        return np.array([logits[text] for text in inputs])


CANDS = [("a", "flat"), ("b", "loss"), ("c", "gain")]


def test_ranks_by_sentiment_and_reverses_for_con():
    r = SentimentReranker(model=StubModel())
    assert [d for d, _ in r.rerank("any claim", "pro", CANDS)] == ["c", "a", "b"]
    assert [d for d, _ in r.rerank("any claim", "con", CANDS)] == ["b", "a", "c"]
    assert r.rerank("any claim", "pro", []) == []
    with pytest.raises(ValueError):
        r.rerank("any claim", "neither", CANDS)
