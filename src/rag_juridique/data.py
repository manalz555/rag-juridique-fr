"""Téléchargement et chargement du jeu de données BSARD.

BSARD (Belgian Statutory Article Retrieval Dataset, Louis et Spanakis, ACL 2022) contient
22 633 articles de loi belges en français et plus de 1 100 questions de citoyens, chacune
reliée par des juristes aux articles qui y répondent. Licence CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from .config import RAW_DIR

BSARD_URL = "https://huggingface.co/datasets/maastrichtlawtech/bsard/resolve/main/{}"
FILES = {
    "articles.csv": "articles.csv",
    "questions_train.csv": "questions_train.csv",
    "questions_test.csv": "questions_test.csv",
    "LICENSE_BSARD.txt": "LICENSE.txt",
}


def download(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    """Télécharge les fichiers BSARD depuis Hugging Face s'ils sont absents."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        target = raw_dir / local
        if target.exists() and not force:
            continue
        print(f"Téléchargement de {remote}...")
        urllib.request.urlretrieve(BSARD_URL.format(remote), target)


def _clean(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def build_doc_text(reference: str, description: str, article: str) -> str:
    """Texte indexé : la référence (code + numéro) et le chemin hiérarchique donnent du contexte."""
    parts = [p for p in (reference, description, article) if p]
    return "\n".join(parts)


def load_corpus(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge les articles. Colonnes : id, reference, code, description, article, doc_text."""
    df = pd.read_csv(raw_dir / "articles.csv")
    for col in ("reference", "code", "description", "article"):
        df[col] = df[col].map(_clean)
    df["doc_text"] = [
        build_doc_text(r, d, a) for r, d, a in zip(df.reference, df.description, df.article, strict=True)
    ]
    df["id"] = df["id"].astype(int)
    return df[["id", "reference", "code", "description", "article", "doc_text"]].reset_index(drop=True)


def parse_ids(value) -> list[int]:
    return [int(x) for x in str(value).split(",") if x.strip()]


def load_questions(split: str = "test", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge les questions. La colonne `relevant` contient la liste des articles pertinents."""
    df = pd.read_csv(raw_dir / f"questions_{split}.csv")
    df["relevant"] = df["article_ids"].map(parse_ids)
    for col in ("category", "subcategory", "question"):
        df[col] = df[col].map(_clean)
    return df[["id", "question", "category", "subcategory", "relevant"]].reset_index(drop=True)
