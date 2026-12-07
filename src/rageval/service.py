from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .bm25 import BM25Retriever
from .data import Doc
from .dense import DenseRetriever
from .hybrid import HybridRetriever
from .llm import GeminiLLM
from .rag import RAG

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class Service:
    rag: RAG
    text_of: dict[str, str]
    title_of: dict[str, str]
    n_chunks: int
    model: str


def build_service() -> Service:
    proc = Path(os.getenv("PROC_DIR", "data/processed"))
    manifest = Path(os.getenv("MANIFEST", "data/papers/manifest.csv"))
    min_score = float(os.getenv("MIN_SCORE", "0.6"))  # provisional, not calibrated

    chunks = [json.loads(l) for l in open(proc / "chunks.jsonl", encoding="utf-8")]
    corpus = [Doc(c["id"], c["text"]) for c in chunks]
    titles = dict(pd.read_csv(manifest)[["paper_id", "title"]].itertuples(index=False))

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)
    hybrid = HybridRetriever(bm25, dense)
    llm = GeminiLLM()
    text_of = {d.id: d.text for d in corpus}
    rag = RAG(hybrid, lambda q: dense.search(q, 1)[0][1], llm, text_of, min_score=min_score)
    return Service(rag, text_of, titles, len(corpus), llm.model)
