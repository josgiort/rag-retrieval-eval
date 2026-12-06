import json
from pathlib import Path

import numpy as np
import pandas as pd

from rageval.bm25 import BM25Retriever
from rageval.dense import DenseRetriever
from rageval.evaluation import run_queries
from rageval.hybrid import HybridRetriever
from rageval.metrics import evaluate
from rageval.own_corpus import load_own_corpus

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

corpus, queries, qrels, unanswerable = load_own_corpus()
print(f"chunks={len(corpus)} answerable={len(queries)} unanswerable={len(unanswerable)}")

bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)
hybrid = HybridRetriever(bm25, dense)
methods = {"bm25": bm25, "semantic": dense, "hybrid_rrf": hybrid}

rows, per_query = [], {}
for name, r in methods.items():
    r.search("warmup", 10)
    results, lat = run_queries(r.search, queries, k=10)
    per_query[name] = results
    rows.append({"method": name, **evaluate(results, qrels, k=5),
                 "latency_p50_ms": float(np.percentile(lat, 50)),
                 "latency_p95_ms": float(np.percentile(lat, 95))})

df = pd.DataFrame(rows).set_index("method")
print(df.round(3).to_string())

print("\nRank of the relevant chunk per question (top-10, '-' = not found):")
for qid in queries:
    cells = []
    for name in methods:
        ranked = per_query[name][qid]
        pos = next((i + 1 for i, d in enumerate(ranked) if d in qrels[qid]), None)
        cells.append(f"{name}={pos or '-'}")
    print(f"  {qid}: " + "  ".join(cells))

out = Path("results")
out.mkdir(exist_ok=True)
df.round(4).to_csv(out / "own_corpus_retrieval.csv")
(out / "own_corpus_config.json").write_text(json.dumps(
    {"n_chunks": len(corpus), "n_queries": len(queries), "embedding_cache_key": dense.cache_key}, indent=2))
