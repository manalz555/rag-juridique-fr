"""Pipeline de recherche : BM25, dense, hybride (RRF) et hybride + reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .bm25 import BM25
from .config import DENSE_MODEL, INDEX_DIR, RERANK_DEPTH, RERANK_MAX_LENGTH, RERANK_MODEL, RRF_K
from .dense import DenseIndex
from .fusion import rrf, top_k
from .rerank import Reranker

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    rank: int
    article_id: int
    reference: str
    code: str
    text: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


class RetrievalPipeline:
    def __init__(
        self,
        corpus: pd.DataFrame,
        bm25: BM25,
        dense: DenseIndex | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = RRF_K,
        rerank_depth: int = RERANK_DEPTH,
        fusion_depth: int = 100,
    ):
        self.corpus = corpus
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.rerank_depth = rerank_depth
        self.fusion_depth = fusion_depth

    @classmethod
    def from_disk(cls, dense_model: str = DENSE_MODEL, with_reranker: bool = True) -> RetrievalPipeline:
        from .data import load_corpus

        corpus = load_corpus()
        bm25 = BM25.load(INDEX_DIR / "bm25_stem.pkl")
        dense = DenseIndex.load(dense_model)
        reranker = Reranker(RERANK_MODEL, max_length=RERANK_MAX_LENGTH) if with_reranker else None
        return cls(corpus, bm25, dense, reranker)

    @property
    def available_modes(self) -> list[str]:
        modes = ["bm25"]
        if self.dense is not None:
            modes += ["dense", "hybrid"]
            if self.reranker is not None:
                modes.append("hybrid_rerank")
        return modes

    def candidates(self, query: str, mode: str) -> list[tuple[int, float]]:
        """Liste (indice de ligne du corpus, score), triée par pertinence décroissante."""
        if mode not in self.available_modes:
            raise ValueError(f"Mode '{mode}' indisponible. Modes possibles : {self.available_modes}")
        n = self.fusion_depth
        if mode == "bm25":
            s = self.bm25.scores(query)
            return [(int(i), float(s[i])) for i in top_k(s, n)]
        if mode == "dense":
            s = self.dense.scores(query)
            return [(int(i), float(s[i])) for i in top_k(s, n)]
        lexical = top_k(self.bm25.scores(query), n)
        semantic = top_k(self.dense.scores(query), n)
        fused = rrf([lexical, semantic], k=self.rrf_k, n=n)
        if mode == "hybrid":
            return fused
        ids = [i for i, _ in fused[: self.rerank_depth]]
        texts = self.corpus["doc_text"].iloc[ids].tolist()
        return self.reranker.rerank(query, ids, texts)

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[Hit]:
        hits = []
        for rank, (idx, score) in enumerate(self.candidates(query, mode)[:k], start=1):
            row = self.corpus.iloc[idx]
            hits.append(Hit(rank, int(row["id"]), row["reference"], row["code"], row["article"], score))
        return hits
