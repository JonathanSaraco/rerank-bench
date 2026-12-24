"""Rank by financial sentiment (FinBERT), ignoring which asset the claim is about.

FinBERT reads one text and says whether it is positive, negative, or neutral. It never sees the
claim, so it cannot tell that "Gold up, rupee down" is good for gold and bad for the rupee.
"""
from __future__ import annotations

import numpy as np

from rerank_bench.nli import _softmax


class _TextClassifier:
    """Runs a single-text classifier (CrossEncoder only accepts pairs of texts)."""

    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.config = self.model.config

    def predict(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Raw logits, shape (len(texts), n_labels)."""
        import torch

        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                       max_length=512, return_tensors="pt").to(self.device)
                out.append(self.model(**batch).logits.cpu().numpy())
        return np.concatenate(out)


class SentimentReranker:
    def __init__(self, model_name: str = "ProsusAI/finbert", device: str = "cpu", model=None):
        if model is None:
            model = _TextClassifier(model_name, device)
        self.model = model
        names = {str(label).lower(): int(i) for i, label in model.config.id2label.items()}
        self.pos_idx, self.neg_idx = names["positive"], names["negative"]

    def score_stance(self, claim: str, texts: list[str]) -> np.ndarray:
        """P(positive) - P(negative). `claim` is unused; it keeps the interface of NliReranker."""
        if not texts:
            return np.array([])
        p = _softmax(np.asarray(self.model.predict(texts)))
        return p[:, self.pos_idx] - p[:, self.neg_idx]

    def rerank(self, claim: str, side: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        """side: "pro" puts positive news first, "con" negative news. candidates: (doc_id, text)."""
        if side.lower() not in ("pro", "con"):
            raise ValueError("side must be 'pro' or 'con'")
        if not candidates:
            return []
        scores = self.score_stance(claim, [t for _, t in candidates])
        if side.lower() == "con":
            scores = -scores
        return [(candidates[i][0], float(scores[i])) for i in np.argsort(-scores)]
