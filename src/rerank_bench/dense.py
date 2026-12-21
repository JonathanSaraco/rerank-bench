"""Dense retrieval with a bi-encoder (sentence-transformers) and cached doc embeddings."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# bge models recommend this prefix for queries only (docs get none).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = BGE_QUERY_PREFIX,
        cache_dir: str | Path | None = "cache",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.doc_ids: list[str] = []
        self.doc_vecs: np.ndarray | None = None

    def _cache_path(self, doc_ids: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.md5(("|".join(doc_ids) + self.model_name).encode()).hexdigest()[:12]
        safe = self.model_name.replace("/", "_")
        return self.cache_dir / f"emb_{safe}_{key}.npy"

    def index(self, doc_ids: list[str], texts: list[str]) -> None:
        self.doc_ids = list(doc_ids)
        path = self._cache_path(self.doc_ids)
        if path is not None and path.exists():
            self.doc_vecs = np.load(path)
            return
        self.doc_vecs = self.model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.doc_vecs)

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        if self.doc_vecs is None:
            raise RuntimeError("Call index() before search().")
        q = self.model.encode(self.query_prefix + query, normalize_embeddings=True)
        scores = self.doc_vecs.astype(np.float64) @ q.astype(np.float64)
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]
