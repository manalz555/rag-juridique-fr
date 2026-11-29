"""Métriques de recherche d'information, calculées par question puis moyennées (macro)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Part des articles pertinents retrouvés dans les k premiers résultats."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


def mrr_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Inverse du rang du premier article pertinent (0 s'il n'est pas dans le top k)."""
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """nDCG binaire : récompense les articles pertinents placés tôt dans la liste."""
    dcg = sum(1.0 / math.log2(r + 1) for r, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_run(
    runs: Sequence[Sequence[int]], qrels: Sequence[set[int]], ks: Sequence[int] = (1, 5, 10, 20, 100)
) -> dict[str, float]:
    """Moyenne des métriques sur toutes les questions."""
    n = len(runs)
    out: dict[str, float] = {}
    for k in ks:
        out[f"R@{k}"] = sum(recall_at_k(r, q, k) for r, q in zip(runs, qrels, strict=True)) / n
    out["P@1"] = sum(precision_at_k(r, q, 1) for r, q in zip(runs, qrels, strict=True)) / n
    out["MRR@10"] = sum(mrr_at_k(r, q, 10) for r, q in zip(runs, qrels, strict=True)) / n
    out["nDCG@10"] = sum(ndcg_at_k(r, q, 10) for r, q in zip(runs, qrels, strict=True)) / n
    return out
