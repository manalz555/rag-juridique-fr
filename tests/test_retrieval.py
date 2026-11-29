import numpy as np
import pytest

from rag_juridique.bm25 import BM25
from rag_juridique.fusion import minmax, rrf, top_k, weighted
from rag_juridique.text import tokenize

from .conftest import DOCS


def test_tokenize_removes_stopwords_stems_and_strips_accents():
    tokens = tokenize("Les locataires ont résilié le bail")
    assert "les" not in tokens and "le" not in tokens
    assert "locatair" in tokens  # racinisation
    assert all(t == t.encode("ascii", "ignore").decode() for t in tokens)  # sans accents


def test_tokenize_without_stemming_keeps_full_words():
    assert "locataires" in tokenize("Les locataires", stem=False)


def test_bm25_ranks_matching_document_first():
    bm25 = BM25().fit(DOCS)
    assert bm25.search("préavis pour résilier le bail", k=1)[0][0] == 0
    assert bm25.search("licenciement par l'employeur", k=1)[0][0] == 3


def test_bm25_stemming_matches_inflected_forms():
    bm25 = BM25(stem=True).fit(DOCS)
    assert bm25.search("licenciements", k=1)[0][0] == 3


def test_bm25_unknown_query_returns_zero_scores():
    bm25 = BM25().fit(DOCS)
    assert np.all(bm25.scores("xyzzy") == 0)


def test_bm25_save_and_load_roundtrip(tmp_path):
    bm25 = BM25().fit(DOCS)
    bm25.save(tmp_path / "bm25.pkl")
    loaded = BM25.load(tmp_path / "bm25.pkl")
    np.testing.assert_allclose(loaded.scores("loyer indexé"), bm25.scores("loyer indexé"))


def test_top_k_is_sorted_descending():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert top_k(s, 3).tolist() == [1, 3, 2]


def test_rrf_rewards_documents_ranked_well_by_both_lists():
    fused = rrf([np.array([1, 2, 3]), np.array([2, 1, 4])], k=60)
    assert {fused[0][0], fused[1][0]} == {1, 2}
    assert fused[-1][0] in (3, 4)


def test_weighted_fusion_extremes():
    lex, dense = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert np.argmax(weighted(lex, dense, 0.0)) == 0
    assert np.argmax(weighted(lex, dense, 1.0)) == 1


def test_minmax_constant_vector():
    assert np.all(minmax(np.ones(3)) == 0)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_pipeline_all_modes_return_hits(pipeline, mode):
    hits = pipeline.search("Quel préavis pour quitter mon logement loué ?", k=3, mode=mode)
    assert 1 <= len(hits) <= 3
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.article_id in {101, 102, 103, 104, 105} for h in hits)


def test_pipeline_reranker_changes_order(pipeline):
    hits = pipeline.search("bail", k=2, mode="hybrid_rerank")
    assert "loyer" in hits[0].text.lower()


def test_pipeline_rejects_unknown_mode(pipeline):
    with pytest.raises(ValueError):
        pipeline.search("bail", mode="inconnu")
