"""Recherche dense : embeddings de phrases et similarité cosinus exacte.

Avec 22 633 vecteurs de 384 dimensions (35 Mo), un produit matriciel numpy est exact et
prend environ une milliseconde : un index approché (FAISS, HNSW) n'apporterait rien ici.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from .config import INDEX_DIR, model_slug


def prefixes_for(model_name: str) -> tuple[str, str]:
    """Les modèles E5 attendent des préfixes différents pour les requêtes et les passages."""
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


class DenseIndex:
    def __init__(self, model_name: str, embeddings: np.ndarray | None = None, max_seq_length: int = 512):
        self.model_name = model_name
        self.embeddings = embeddings
        self.max_seq_length = max_seq_length
        self.query_prefix, self.passage_prefix = prefixes_for(model_name)

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(self.model_name, device="cpu")
        m.max_seq_length = self.max_seq_length
        return m

    def build(self, docs: list[str], batch_size: int = 32) -> DenseIndex:
        texts = [self.passage_prefix + d for d in docs]
        self.embeddings = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return self

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        texts = [self.query_prefix + q for q in queries]
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        return self.embeddings @ self.encode_queries([query])[0]

    def scores_from_vector(self, query_vec: np.ndarray) -> np.ndarray:
        return self.embeddings @ query_vec

    @staticmethod
    def paths(model_name: str, index_dir: Path = INDEX_DIR) -> tuple[Path, Path]:
        slug = model_slug(model_name)
        return index_dir / f"dense_{slug}.npy", index_dir / f"dense_{slug}.json"

    def save(self, index_dir: Path = INDEX_DIR) -> None:
        emb_path, meta_path = self.paths(self.model_name, index_dir)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, self.embeddings)
        meta = {"model": self.model_name, "shape": list(self.embeddings.shape),
                "max_seq_length": self.max_seq_length}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_name: str, index_dir: Path = INDEX_DIR) -> DenseIndex:
        emb_path, meta_path = cls.paths(model_name, index_dir)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(model_name, np.load(emb_path), meta.get("max_seq_length", 512))
