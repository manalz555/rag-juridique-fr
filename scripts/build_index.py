"""Construit les index de recherche : BM25 (avec et sans racinisation) et embeddings denses.

Usage :
    python scripts/build_index.py                       # BM25 + modèle dense par défaut
    python scripts/build_index.py --dense intfloat/multilingual-e5-base
    python scripts/build_index.py --skip-dense          # BM25 seulement (quelques secondes)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_juridique.bm25 import BM25  # noqa: E402
from rag_juridique.config import DENSE_MODEL, INDEX_DIR  # noqa: E402
from rag_juridique.data import download, load_corpus  # noqa: E402
from rag_juridique.dense import DenseIndex  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense", nargs="*", default=[DENSE_MODEL], help="modèles d'embeddings à indexer")
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    download()
    corpus = load_corpus()
    docs = corpus["doc_text"].tolist()
    print(f"{len(docs)} articles chargés.")

    for stem in (True, False):
        t0 = time.perf_counter()
        bm25 = BM25(stem=stem).fit(docs)
        name = "bm25_stem.pkl" if stem else "bm25_nostem.pkl"
        bm25.save(INDEX_DIR / name)
        print(f"BM25 ({'avec' if stem else 'sans'} racinisation) : {len(bm25.vocab)} termes, "
              f"{time.perf_counter() - t0:.1f} s")

    if args.skip_dense:
        return
    for model_name in args.dense:
        t0 = time.perf_counter()
        index = DenseIndex(model_name).build(docs, batch_size=args.batch_size)
        index.save()
        print(f"Dense {model_name} : {index.embeddings.shape}, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
