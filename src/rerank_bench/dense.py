# src/rerank_bench/dense.py
import numpy as np
from sentence_transformers import SentenceTransformer

class DenseRetriever:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.doc_ids = []
        self.doc_vecs = None

    def index(self, doc_ids, texts):
        self.doc_ids = doc_ids
        self.doc_vecs = self.model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
        )

    def search(self, query, k=100):
        # bge models recommend a query prefix; docs get none
        q = self.model.encode(
            "Represent this sentence for searching relevant passages: " + query,
            normalize_embeddings=True,
        )
        scores = self.doc_vecs @ q
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]