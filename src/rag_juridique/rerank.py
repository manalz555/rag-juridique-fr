"""Reranking par cross-encoder : le modèle lit la question et l'article ensemble."""

from __future__ import annotations

from functools import cached_property

import numpy as np


class Reranker:
    def __init__(self, model_name: str, max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.model_name, max_length=self.max_length, device="cpu")

    def score(self, query: str, docs: list[str], batch_size: int = 32) -> np.ndarray:
        if not docs:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, d) for d in docs]
        return np.asarray(self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False))

    def rerank(self, query: str, candidates: list[int], texts: list[str]) -> list[tuple[int, float]]:
        """Réordonne des indices de documents. `texts` est aligné sur `candidates`."""
        s = self.score(query, texts)
        order = np.argsort(-s)
        return [(int(candidates[i]), float(s[i])) for i in order]
