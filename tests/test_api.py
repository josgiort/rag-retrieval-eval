from fastapi.testclient import TestClient

from rageval.api import create_app
from rageval.rag import RAGResult
from rageval.service import Service


class FakeRAG:
    def answer(self, q):
        if "boom" in q:
            raise RuntimeError("llm down")
        if "france" in q.lower():
            return RAGResult(q, "no evidence", True, "low_retrieval_score", 0.4, [], latency_s=0.01)
        return RAGResult(q, "ans [paper_01_c001]", False, "answered", 0.9,
                         ["paper_01_c001"], ["paper_01_c001"], [], False, 0.02)


def fake_service():
    return Service(FakeRAG(), {"paper_01_c001": "text " * 100}, {"paper_01": "Title"}, 1, "fake-model")


def client():
    return TestClient(create_app(fake_service))


def test_health():
    with client() as c:
        assert c.get("/health").json()["n_chunks"] == 1


def test_query_returns_sources():
    with client() as c:
        j = c.post("/query", json={"question": "what is eCLIP?"}).json()
        assert not j["abstained"] and j["sources"][0]["title"] == "Title"


def test_abstention_has_no_sources():
    with client() as c:
        j = c.post("/query", json={"question": "capital of France?"}).json()
        assert j["abstained"] and j["sources"] == []


def test_validation_rejects_short_question():
    with client() as c:
        assert c.post("/query", json={"question": "a"}).status_code == 422


def test_backend_error_is_502_and_counted():
    with client() as c:
        assert c.post("/query", json={"question": "boom boom"}).status_code == 502
        assert c.get("/metrics").json()["counts"]["errors"] == 1
