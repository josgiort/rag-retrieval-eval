from rageval.rag import RAG, ABSTAIN_TOKEN
from rageval.rag import extract_citations

class FakeRetriever:
    def search(self, q, k):
        return [("paper_01_c001", 1.0), ("paper_01_c002", 0.5)][:k]


class FakeLLM:
    def __init__(self, out):
        self.out, self.calls = out, 0

    def generate(self, prompt, system=None):
        self.calls += 1
        return self.out


TEXTS = {"paper_01_c001": "alpha", "paper_01_c002": "beta"}


def make(out, score, min_score=0.6):
    llm = FakeLLM(out)
    return RAG(FakeRetriever(), lambda q: score, llm, TEXTS, min_score=min_score), llm


def test_low_score_abstains_without_calling_llm():
    rag, llm = make("anything", score=0.3)
    r = rag.answer("q")
    assert r.abstained and r.reason == "low_retrieval_score" and llm.calls == 0


def test_llm_abstention_token():
    rag, _ = make(ABSTAIN_TOKEN, score=0.9)
    r = rag.answer("q")
    assert r.abstained and r.reason == "llm_abstained"


def test_valid_and_invalid_citations_are_separated():
    rag, _ = make("Fact [paper_01_c001] and invented [paper_09_c999].", score=0.9)
    r = rag.answer("q")
    assert r.valid_citations == ["paper_01_c001"]
    assert r.invalid_citations == ["paper_09_c999"]
    assert not r.uncited


def test_answer_without_citations_is_flagged():
    rag, _ = make("A claim with no citation.", score=0.9)
    assert rag.answer("q").uncited    

def test_extract_grouped_and_separate_citations():
    t = "A [paper_06_c001, paper_06_c004]. B [paper_01_c002]. C [paper_06_c001]."
    assert extract_citations(t) == ["paper_06_c001", "paper_06_c004", "paper_01_c002"]
