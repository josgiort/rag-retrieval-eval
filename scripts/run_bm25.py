import time
import numpy as np
from rageval.data import load_scifact
from rageval.bm25 import BM25Retriever
from rageval.metrics import evaluate

corpus, queries, qrels = load_scifact()
print(f"docs={len(corpus)} queries={len(queries)}")

retriever = BM25Retriever(corpus)

results, latencies = {}, []
for qid, text in queries.items():
    t0 = time.perf_counter()
    hits = retriever.search(text, k=10)
    latencies.append((time.perf_counter() - t0) * 1000)
    results[qid] = [doc_id for doc_id, _ in hits]

print(evaluate(results, qrels, k=5))
print(f"latency ms: p50={np.percentile(latencies, 50):.1f} p95={np.percentile(latencies, 95):.1f}")
