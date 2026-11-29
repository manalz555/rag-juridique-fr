"""BM25 Okapi implémenté avec une matrice creuse (scipy), sans dépendance de recherche externe.

Toute la pondération BM25 est précalculée à l'indexation : chercher revient à sommer
quelques colonnes de la matrice, ce qui prend quelques millisecondes sur 22 000 articles.
"""

from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, stem: bool = True):
        self.k1 = k1
        self.b = b
        self.stem = stem
        self.vocab: dict[str, int] = {}
        self.weights: sparse.csc_matrix | None = None
        self.n_docs = 0

    def fit(self, docs: list[str]) -> BM25:
        rows, cols, counts = [], [], []
        for i, doc in enumerate(docs):
            for term, tf in Counter(tokenize(doc, self.stem)).items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                counts.append(tf)
        self.n_docs = len(docs)
        tf = sparse.csr_matrix(
            (np.asarray(counts, dtype=np.float32), (rows, cols)), shape=(self.n_docs, len(self.vocab))
        )
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg_len = doc_len.mean() if self.n_docs else 0.0
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # Pondération BM25 appliquée à chaque entrée non nulle de la matrice terme-document.
        row_of_entry = np.repeat(np.arange(self.n_docs), np.diff(tf.indptr))
        norm = self.k1 * (1.0 - self.b + self.b * doc_len[row_of_entry] / avg_len)
        tf.data = idf[tf.indices] * tf.data * (self.k1 + 1.0) / (tf.data + norm)
        self.weights = tf.tocsc()
        return self

    def scores(self, query: str) -> np.ndarray:
        """Score BM25 de chaque document pour la requête (vecteur de taille n_docs)."""
        ids = [self.vocab[t] for t in tokenize(query, self.stem) if t in self.vocab]
        if not ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: Path) -> BM25:
        obj = cls()
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        return obj
