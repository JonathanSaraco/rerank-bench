# src/rerank_bench/rerank.py
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, candidates, top_n=10):
        """candidates: list of (doc_id, text)"""
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
        return [(doc_id, float(s)) for (doc_id, _), s in ranked[:top_n]]