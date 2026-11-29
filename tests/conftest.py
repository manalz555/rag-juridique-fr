import numpy as np
import pandas as pd
import pytest

from rag_juridique.bm25 import BM25
from rag_juridique.pipeline import RetrievalPipeline

DOCS = [
    "Le bail de résidence principale peut être résilié par le locataire moyennant un préavis de trois mois.",
    "Le loyer ne peut être indexé qu'une fois par an, à la date anniversaire du bail.",
    "Le divorce par consentement mutuel suppose un accord des époux sur leurs droits respectifs.",
    "L'employeur doit notifier le licenciement par lettre recommandée.",
    "L'allocation de naissance est due pour tout enfant né vivant ou mort-né.",
]


class FakeDense:
    """Embeddings déterministes : un vecteur par document, la requête choisit le document visé."""

    def __init__(self, n):
        self.embeddings = np.eye(n, dtype=np.float32)

    def scores(self, query: str) -> np.ndarray:
        target = 2 if "divorce" in query.lower() else 0
        s = np.full(len(self.embeddings), 0.1, dtype=np.float32)
        s[target] = 0.9
        return s


class FakeReranker:
    """Remonte en tête le document qui contient le mot 'loyer'."""

    def rerank(self, query, candidates, texts):
        scored = [(c, 1.0 if "loyer" in t.lower() else 0.0) for c, t in zip(candidates, texts, strict=True)]
        return sorted(scored, key=lambda x: -x[1])


@pytest.fixture
def corpus() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [101, 102, 103, 104, 105],
        "reference": [f"Art. {i}, Code test" for i in range(1, 6)],
        "code": ["Code test"] * 5,
        "description": [""] * 5,
        "article": DOCS,
        "doc_text": DOCS,
    })


@pytest.fixture
def pipeline(corpus) -> RetrievalPipeline:
    bm25 = BM25().fit(corpus["doc_text"].tolist())
    return RetrievalPipeline(corpus, bm25, FakeDense(len(corpus)), FakeReranker(), fusion_depth=5, rerank_depth=5)
