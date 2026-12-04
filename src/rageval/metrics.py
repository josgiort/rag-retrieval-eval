"""Retrieval metrics. `ranked` is a list of doc ids ordered by score;
`relevant` is the set of relevant doc ids for that query."""
from __future__ import annotations


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / k


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def evaluate(
    results: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 5
) -> dict[str, float]:
    """Average metrics over queries that have at least one relevant doc."""
    qids = [q for q in results if qrels.get(q)]
    n = len(qids)
    return {
        f"recall@{k}": sum(recall_at_k(results[q], qrels[q], k) for q in qids) / n,
        f"precision@{k}": sum(precision_at_k(results[q], qrels[q], k) for q in qids) / n,
        "mrr": sum(reciprocal_rank(results[q], qrels[q]) for q in qids) / n,
        "n_queries": n,
    }
