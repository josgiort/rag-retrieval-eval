from __future__ import annotations
import re
from rank_bm25 import BM25Okapi
from .data import Doc

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "in", "on", "and", "or", "to", "is", "are", "for",
         "with", "by", "at", "as", "that", "this", "it", "from", "be", "was", "were"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    def __init__(self, docs: list[Doc]):
        self.ids = [d.id for d in docs]
        self.index = BM25Okapi([tokenize(d.text) for d in docs])

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self.index.get_scores(tokenize(query))
        top = scores.argsort()[::-1][:k]
        return [(self.ids[i], float(scores[i])) for i in top]
