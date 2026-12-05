from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. Each ranking is a list of doc ids, best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(self, lexical, dense, rrf_k: int = 60, candidates: int = 100):
        self.lexical, self.dense = lexical, dense
        self.rrf_k, self.candidates = rrf_k, candidates

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        rankings = [
            [d for d, _ in self.lexical.search(query, self.candidates)],
            [d for d, _ in self.dense.search(query, self.candidates)],
        ]
        return rrf(rankings, self.rrf_k)[:k]
