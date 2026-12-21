"""Stance-aware scoring with a Natural Language Inference (NLI) cross-encoder.

An NLI model reads (premise, hypothesis) and outputs probabilities for
contradiction / entailment / neutral. Here the premise is the argument text
and the hypothesis is the claim:
  - query asks for arguments SUPPORTING the claim -> rank by P(entailment) - P(contradiction)
  - query asks for arguments OPPOSING the claim   -> rank by the reverse

Caveat: NLI models are trained on short sentence pairs. "This argument supports
the claim" is not exactly "this text entails the claim", and long arguments get
truncated. Treat it as a stance-aware baseline, not a perfect stance detector.
"""
from __future__ import annotations

import numpy as np


def label_indices(id2label: dict) -> tuple[int, int]:
    """Return (contradiction_idx, entailment_idx) by reading the model's own label names."""
    names = {int(i): str(label).lower() for i, label in id2label.items()}
    contra = [i for i, n in names.items() if "contradiction" in n]
    entail = [i for i, n in names.items() if "entailment" in n]
    if len(contra) != 1 or len(entail) != 1:
        raise ValueError(f"Can't find entailment/contradiction labels in {names}")
    return contra[0], entail[0]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class NliReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        model=None,  # injectable for tests
    ):
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device, max_length=512)
        self.model_name = model_name
        self.model = model
        config = getattr(model, "config", None) or model.model.config
        self.contra_idx, self.entail_idx = label_indices(config.id2label)

    def probs(self, claim: str, texts: list[str]) -> np.ndarray:
        """Class probabilities, shape (len(texts), 3). Premise = text, hypothesis = claim."""
        pairs = [(text, claim) for text in texts]
        p = np.asarray(self.model.predict(pairs, batch_size=16, show_progress_bar=False))
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):  # got raw logits
            p = _softmax(p)
        return p

    def score_stance(self, claim: str, texts: list[str]) -> np.ndarray:
        """P(entailment) - P(contradiction): higher means the text leans toward supporting the claim."""
        if not texts:
            return np.array([])
        p = self.probs(claim, texts)
        return p[:, self.entail_idx] - p[:, self.contra_idx]

    def rerank(
        self, claim: str, side: str, candidates: list[tuple[str, str]]
    ) -> list[tuple[str, float]]:
        """side: "pro" ranks by entail - contra, "con" by the reverse. candidates: (doc_id, text)."""
        if not candidates:
            return []
        if side.lower() not in ("pro", "con"):
            raise ValueError("side must be 'pro' or 'con'")
        p = self.probs(claim, [text for _, text in candidates])
        stance = p[:, self.entail_idx] - p[:, self.contra_idx]  # what stance_auroc.py validated
        scores = stance if side.lower() == "pro" else -stance
        order = np.argsort(-scores)
        return [(candidates[i][0], float(scores[i])) for i in order]
