from types import SimpleNamespace

from fastapi.testclient import TestClient

from rag_juridique.api import app, get_generator, get_pipeline
from rag_juridique.generate import Generator, build_context, extract_citations
from rag_juridique.pipeline import Hit

HITS = [
    Hit(1, 101, "Art. 1, Code test", "Code test", "Le préavis est de trois mois.", 0.9),
    Hit(2, 102, "Art. 2, Code test", "Code test", "Le loyer est indexé une fois par an.", 0.5),
]


def test_extract_citations_separates_valid_and_invalid():
    valid, invalid = extract_citations("Préavis de trois mois [1]. Indexation annuelle [2, 7]. Voir [1; 2].", 2)
    assert valid == [1, 2]
    assert invalid == [7]


def test_build_context_numbers_articles():
    ctx = build_context("Quel préavis ?", HITS)
    assert 'numero="1"' in ctx and 'numero="2"' in ctx
    assert ctx.endswith("Question : Quel préavis ?")


def test_extractive_mode_cites_every_source():
    ans = Generator(mode="extractive").answer("Quel préavis ?", HITS)
    assert ans.generation_mode == "extractive"
    assert ans.citations == [1, 2]
    assert "[1] Art. 1, Code test" in ans.text


class FakeMessages:
    def __init__(self, text):
        self.text = text
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason="end_turn", model=kwargs["model"],
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
        )


def fake_client(text):
    messages = FakeMessages(text)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_llm_mode_uses_sources_and_checks_citations():
    client, messages = fake_client("Le préavis est de trois mois [1]. Voir aussi [3].")
    ans = Generator(mode="llm", client=client).answer("Quel préavis ?", HITS)
    assert ans.generation_mode == "llm"
    assert ans.citations == [1]
    assert ans.invalid_citations == [3]
    assert "<article" in messages.kwargs["messages"][0]["content"]
    assert messages.kwargs["fallbacks"] == "default"


def test_auto_mode_falls_back_to_extractive_without_credentials():
    class NoCredentials:
        @property
        def beta(self):
            raise TypeError("Could not resolve authentication method")

    ans = Generator(mode="auto", client=NoCredentials()).answer("Quel préavis ?", HITS)
    assert ans.generation_mode == "extractive"
    assert ans.warning


class FakePipeline:
    available_modes = ["bm25", "dense", "hybrid", "hybrid_rerank"]

    def search(self, query, k=5, mode="hybrid_rerank"):
        if mode not in self.available_modes:
            raise ValueError("mode")
        return HITS[:k]


def make_client():
    app.dependency_overrides[get_pipeline] = FakePipeline
    app.dependency_overrides[get_generator] = lambda: Generator(mode="extractive")
    return TestClient(app)


def test_api_health():
    assert make_client().get("/health").json()["status"] == "ok"


def test_api_search_returns_hits():
    r = make_client().post("/search", json={"question": "Quel préavis ?", "k": 2, "mode": "bm25"})
    assert r.status_code == 200
    assert [h["article_id"] for h in r.json()["hits"]] == [101, 102]


def test_api_ask_returns_answer_and_sources():
    r = make_client().post("/ask", json={"question": "Quel préavis ?", "k": 2})
    body = r.json()
    assert r.status_code == 200
    assert body["generation_mode"] == "extractive"
    assert len(body["sources"]) == 2


def test_api_validates_input():
    client = make_client()
    assert client.post("/search", json={"question": "a"}).status_code == 422
    assert client.post("/search", json={"question": "Quel préavis ?", "mode": "magie"}).status_code == 422
    assert client.post("/search", json={"question": "Quel préavis ?", "k": 99}).status_code == 422
