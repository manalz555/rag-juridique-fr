"""Fusion de plusieurs classements : Reciprocal Rank Fusion et combinaison pondérée de scores."""

from __future__ import annotations

import numpy as np


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices des k meilleurs scores, triés par score décroissant."""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])]


def rrf(rankings: list[np.ndarray], k: int = 60, n: int = 100) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion (Cormack et al., 2009) : score = somme de 1 / (k + rang).

    Insensible à l'échelle des scores, donc robuste pour combiner BM25 et similarité cosinus.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[int(doc)] = fused.get(int(doc), 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda x: -x[1])
    return ordered[:n]


def minmax(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def weighted(lexical: np.ndarray, dense: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * dense + (1 - alpha) * lexical, après normalisation min-max de chaque score."""
    return alpha * minmax(dense) + (1.0 - alpha) * minmax(lexical)
