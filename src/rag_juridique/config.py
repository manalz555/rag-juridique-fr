"""Configuration centralisée. Chaque valeur peut être surchargée par une variable d'environnement."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = Path(os.getenv("RAG_RESULTS_DIR", ROOT / "results"))

# Modèle d'embeddings multilingue (384 dimensions, tourne bien sur CPU).
DENSE_MODEL = os.getenv("RAG_DENSE_MODEL", "intfloat/multilingual-e5-small")
# Cross-encoder multilingue entraîné sur mMARCO (dont le français).
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# Profondeur de candidats envoyés au reranker, fixée a priori (pas choisie sur le jeu de test).
RERANK_DEPTH = int(os.getenv("RAG_RERANK_DEPTH", "50"))
# Longueur maximale (en tokens) de la paire question + article lue par le reranker.
# 256 couvre entièrement environ 70 % des articles et divise le temps de calcul CPU par deux.
RERANK_MAX_LENGTH = int(os.getenv("RAG_RERANK_MAX_LENGTH", "256"))
# Constante k de la fusion Reciprocal Rank Fusion (valeur standard de la littérature).
RRF_K = int(os.getenv("RAG_RRF_K", "60"))

# Génération (optionnelle) : sans clé API, le système répond en mode extractif.
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "claude-opus-5-5")
LLM_EFFORT = os.getenv("RAG_LLM_EFFORT", "medium")


def model_slug(name: str) -> str:
    """Nom de fichier sûr pour un identifiant de modèle Hugging Face."""
    return name.replace("/", "__")
