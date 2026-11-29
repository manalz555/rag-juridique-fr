"""Génération de la réponse à partir des articles retrouvés, avec citations vérifiées.

Deux modes :
- « llm » : Claude rédige une réponse qui cite les articles fournis ([1], [2]...).
- « extractive » : sans identifiants d'API, le système renvoie les extraits des articles
  les plus pertinents. La démo et l'évaluation fonctionnent donc sans compte payant.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

from .config import LLM_EFFORT, LLM_MODEL
from .pipeline import Hit

SYSTEM_PROMPT = """Tu es un assistant d'information juridique sur le droit belge. Tu réponds en français, \
uniquement à partir des articles de loi fournis entre balises <article>, à des citoyens sans formation juridique.

Chaque affirmation qui s'appuie sur un article se termine par le numéro de cet article entre crochets, \
par exemple [2] ou [1, 3]. N'utilise que les numéros fournis. Si les articles ne suffisent pas pour répondre, \
dis-le clairement plutôt que de compléter avec des connaissances extérieures.

Réponds en un court paragraphe de 3 à 8 phrases dans un langage simple. Termine par une phrase qui rappelle \
qu'il s'agit d'une information générale et non d'un avis juridique."""

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


@dataclass
class Answer:
    text: str
    generation_mode: str
    sources: list[Hit]
    citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    model: str | None = None
    latency_ms: float = 0.0
    warning: str | None = None


def extract_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Sépare les numéros cités qui renvoient à une source fournie de ceux qui n'existent pas."""
    cited: set[int] = set()
    for group in _CITATION_RE.findall(text):
        cited.update(int(x) for x in re.split(r"[,;]", group))
    valid = sorted(c for c in cited if 1 <= c <= n_sources)
    invalid = sorted(c for c in cited if not 1 <= c <= n_sources)
    return valid, invalid


def build_context(question: str, hits: list[Hit]) -> str:
    blocks = [
        f'<article numero="{i}" reference="{h.reference}">\n{h.text}\n</article>'
        for i, h in enumerate(hits, start=1)
    ]
    return "\n\n".join(blocks) + f"\n\nQuestion : {question}"


def extractive_answer(hits: list[Hit], max_chars: int = 320) -> str:
    if not hits:
        return "Aucun article pertinent n'a été trouvé pour cette question."
    lines = ["Articles de loi les plus pertinents pour votre question :"]
    for i, h in enumerate(hits, start=1):
        excerpt = h.text if len(h.text) <= max_chars else h.text[:max_chars].rsplit(" ", 1)[0] + "…"
        lines.append(f"[{i}] {h.reference} : {excerpt}")
    return "\n\n".join(lines)


class Generator:
    def __init__(self, model: str = LLM_MODEL, effort: str = LLM_EFFORT, mode: str | None = None, client=None):
        self.model = model
        self.effort = effort
        self.mode = mode or os.getenv("RAG_GENERATION", "auto")  # auto | llm | extractive
        self._client = client
        self._llm_unavailable: str | None = None

    @property
    def client(self):
        if self._client is None:
            import anthropic

            # Les identifiants viennent de l'environnement (ANTHROPIC_API_KEY) ou d'un profil `ant auth login`.
            self._client = anthropic.Anthropic()
        return self._client

    def _call_llm(self, question: str, hits: list[Hit]) -> tuple[str, str]:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            # Si le modèle principal refuse une requête, l'API la relance sur un modèle de repli.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": build_context(question, hits)}],
        )
        if response.stop_reason == "refusal":
            return "Le modèle n'a pas pu répondre à cette question.", response.model
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if response.stop_reason == "max_tokens":
            text += "\n\n(Réponse tronquée.)"
        return text, response.model

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        t0 = time.perf_counter()
        if self.mode != "extractive" and not self._llm_unavailable and hits:
            import anthropic

            try:
                text, model = self._call_llm(question, hits)
                valid, invalid = extract_citations(text, len(hits))
                return Answer(text, "llm", hits, valid, invalid, model, (time.perf_counter() - t0) * 1000)
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, TypeError) as exc:
                # TypeError : le SDK n'a trouvé aucun identifiant. On bascule en mode extractif.
                if self.mode == "llm":
                    raise
                reason = "aucune clé API Anthropic trouvée" if isinstance(exc, TypeError) else "clé API refusée"
                self._llm_unavailable = f"Génération par LLM désactivée : {reason}. Réponse extractive."
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.APIStatusError) as exc:
                if self.mode == "llm":
                    raise
                warning = f"Erreur de l'API ({type(exc).__name__}), réponse extractive à la place."
                return self._extractive(hits, t0, warning)
        return self._extractive(hits, t0, self._llm_unavailable)

    @staticmethod
    def _extractive(hits: list[Hit], t0: float, warning: str | None) -> Answer:
        return Answer(
            extractive_answer(hits), "extractive", hits, list(range(1, len(hits) + 1)), [], None,
            (time.perf_counter() - t0) * 1000, warning,
        )
