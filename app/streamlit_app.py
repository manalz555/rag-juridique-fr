"""Interface de démonstration. Lancer avec : streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_juridique.config import RESULTS_DIR  # noqa: E402
from rag_juridique.generate import Generator  # noqa: E402
from rag_juridique.pipeline import RetrievalPipeline  # noqa: E402

MODE_LABELS = {
    "hybrid_rerank": "Hybride + reranker (recommandé)",
    "hybrid": "Hybride (BM25 + dense, RRF)",
    "dense": "Dense seul (embeddings)",
    "bm25": "BM25 seul (mots-clés)",
}
EXAMPLES = [
    "Quelles sont les conditions pour divorcer par consentement mutuel ?",
    "Quel préavis dois-je respecter pour quitter mon logement loué à Bruxelles ?",
    "Mon propriétaire peut-il augmenter le loyer en cours de bail à Bruxelles ?",
    "Peut-on contester une reconnaissance de paternité ?",
]

st.set_page_config(page_title="RAG juridique FR", layout="wide")


@st.cache_resource(show_spinner="Chargement des index et des modèles...")
def load() -> tuple[RetrievalPipeline, Generator]:
    import anthropic  # noqa: F401  (import lent sous Windows, fait une seule fois ici)

    pipeline = RetrievalPipeline.from_disk()
    pipeline.search("préchauffage", k=1, mode="hybrid_rerank")  # charge les modèles une fois
    return pipeline, Generator()


def load_metrics() -> dict | None:
    path = RESULTS_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def highlight_citations(text: str) -> str:
    return re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", r"**[\1]**", text)


pipeline, generator = load()

with st.sidebar:
    st.header("Réglages")
    mode = st.radio("Méthode de recherche", list(MODE_LABELS), format_func=MODE_LABELS.get)
    k = st.slider("Nombre d'articles", 1, 10, 5)
    metrics = load_metrics()
    if metrics:
        best = metrics["configs"][-1]
        st.divider()
        st.subheader("Évaluation")
        st.caption(f"{best['label']}, sur 222 questions réelles annotées par des juristes :")
        c1, c2 = st.columns(2)
        c1.metric("Rappel@10", f"{best['metrics']['R@10']:.1%}")
        c2.metric("nDCG@10", f"{best['metrics']['nDCG@10']:.3f}")
    st.divider()
    st.caption(
        "Corpus : 22 633 articles de loi belges (jeu de données BSARD, CC BY-NC-SA 4.0). "
        "Information générale, pas un avis juridique."
    )

st.title("Assistant juridique : la loi belge, articles à l'appui")
st.write("Posez une question en français. Le système retrouve les articles de loi pertinents parmi "
         "22 633 et rédige une réponse qui cite ses sources.")

st.caption("Exemples :")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    if cols[i % 2].button(example, use_container_width=True):
        st.session_state["question"] = example

question = st.text_area("Votre question", key="question", height=80,
                        placeholder="Exemple : quelles sont les conditions pour divorcer par consentement mutuel ?")

if st.button("Rechercher", type="primary", disabled=not question.strip()):
    t0 = time.perf_counter()
    hits = pipeline.search(question, k=k, mode=mode)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    answer = generator.answer(question, hits)

    st.subheader("Réponse")
    if answer.generation_mode == "extractive":
        st.info("Mode sans LLM : aucune clé API configurée, voici les extraits des articles les plus pertinents.")
    st.markdown(highlight_citations(answer.text))
    if answer.invalid_citations:
        st.warning(f"Citations ne renvoyant à aucune source fournie : {answer.invalid_citations}")
    st.caption(f"Recherche : {retrieval_ms:.0f} ms · Génération : {answer.latency_ms:.0f} ms"
               + (f" · Modèle : {answer.model}" if answer.model else ""))

    st.subheader("Sources")
    for i, hit in enumerate(hits, start=1):
        cited = " · citée" if i in answer.citations else ""
        with st.expander(f"[{i}] {hit.reference}{cited}", expanded=i == 1):
            st.caption(f"{hit.code} · score {hit.score:.3f} · article n° {hit.article_id} du corpus")
            st.write(hit.text)
