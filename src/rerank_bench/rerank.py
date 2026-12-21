"""Cross-encoder reranking: scores (query, document) pairs jointly."""
from __future__ import annotations

from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu"):
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
        top_n: int | None = None,
    ) -> list[tuple[str, float]]:
        """candidates: list of (doc_id, text). Returns (doc_id, score), best first."""
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
        out = [(doc_id, float(s)) for (doc_id, _), s in ranked]
        return out if top_n is None else out[:top_n]
