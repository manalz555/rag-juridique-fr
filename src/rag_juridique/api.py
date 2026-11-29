"""API REST (FastAPI). Lancer avec : uvicorn rag_juridique.api:app --app-dir src"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .generate import Generator
from .pipeline import MODES, RetrievalPipeline


@lru_cache(maxsize=1)
def get_pipeline() -> RetrievalPipeline:
    return RetrievalPipeline.from_disk()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Charge les index et les modèles au démarrage pour que la première requête soit rapide.
    if os.getenv("RAG_PRELOAD", "1") == "1":
        import anthropic  # noqa: F401  (import lent sous Windows, fait une fois au démarrage)

        get_pipeline().search("préchauffage", k=1, mode="hybrid_rerank")
        get_generator()
    yield


app = FastAPI(
    title="RAG juridique FR",
    version=__version__,
    description="Recherche d'articles de loi belges et réponses citées. Information générale, pas un avis juridique.",
    lifespan=lifespan,
)


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    return Generator()


Mode = Literal[MODES]  # type: ignore[valid-type]


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid_rerank"


class HitOut(BaseModel):
    rank: int
    article_id: int
    reference: str
    code: str
    text: str
    score: float


class SearchResponse(BaseModel):
    hits: list[HitOut]
    mode: str
    latency_ms: float


class AskResponse(BaseModel):
    answer: str
    generation_mode: str
    model: str | None
    citations: list[int]
    invalid_citations: list[int]
    sources: list[HitOut]
    retrieval_ms: float
    generation_ms: float
    warning: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


def _search(req: SearchRequest, pipeline: RetrievalPipeline):
    try:
        return pipeline.search(req.question, k=req.k, mode=req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, pipeline: RetrievalPipeline = Depends(get_pipeline)) -> SearchResponse:
    t0 = time.perf_counter()
    hits = _search(req, pipeline)
    return SearchResponse(
        hits=[HitOut(**h.to_dict()) for h in hits], mode=req.mode, latency_ms=(time.perf_counter() - t0) * 1000
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    req: SearchRequest,
    pipeline: RetrievalPipeline = Depends(get_pipeline),
    generator: Generator = Depends(get_generator),
) -> AskResponse:
    t0 = time.perf_counter()
    hits = _search(req, pipeline)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    ans = generator.answer(req.question, hits)
    return AskResponse(
        answer=ans.text,
        generation_mode=ans.generation_mode,
        model=ans.model,
        citations=ans.citations,
        invalid_citations=ans.invalid_citations,
        sources=[HitOut(**h.to_dict()) for h in hits],
        retrieval_ms=retrieval_ms,
        generation_ms=ans.latency_ms,
        warning=ans.warning,
    )
