"""BM25 keyword retrieval (the baseline).

Same interface as DenseRetriever: index(doc_ids, texts), search(query, k).
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

# Small stopword list so common words don't dominate scoring.
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or "
    "that the their this to was were which with".split()
)

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = True):
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.doc_ids: list[str] = []
        self.bm25: BM25Okapi | None = None

    def index(self, doc_ids: list[str], texts: list[str]) -> None:
        self.doc_ids = list(doc_ids)
        corpus = [tokenize(t, self.remove_stopwords) for t in texts]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        if self.bm25 is None:
            raise RuntimeError("Call index() before search().")
        q = tokenize(query, self.remove_stopwords)
        scores = self.bm25.get_scores(q)
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]
