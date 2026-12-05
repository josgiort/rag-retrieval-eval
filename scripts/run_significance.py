from itertools import combinations

import pandas as pd

from rageval.bm25 import BM25Retriever
from rageval.data import load_scifact
from rageval.dense import DenseRetriever
from rageval.evaluation import run_queries
from rageval.hybrid import HybridRetriever
from rageval.stats import bootstrap_ci, paired_bootstrap_diff, per_query_metrics

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

corpus, queries, qrels = load_scifact()
bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)
hybrid = HybridRetriever(bm25, dense)
methods = {"bm25": bm25, "semantic": dense, "hybrid_rrf": hybrid}

pq = {}
for name, r in methods.items():
    results, _ = run_queries(r.search, queries, k=10)
    pq[name] = per_query_metrics(results, qrels, k=5)

rows = []
for name, m in pq.items():
    for metric, vals in m.items():
        lo, hi = bootstrap_ci(vals)
        rows.append({"method": name, "metric": metric, "mean": vals.mean(), "ci_low": lo, "ci_high": hi})
ci = pd.DataFrame(rows)
print(ci.round(3).to_string(index=False))

rows = []
for a, b in combinations(methods, 2):
    for metric in pq[a]:
        rows.append({"A": a, "B": b, "metric": metric, **paired_bootstrap_diff(pq[a][metric], pq[b][metric])})
diff = pd.DataFrame(rows)
print("\nPaired differences (A - B):")
print(diff.round(3).to_string(index=False))

ci.round(4).to_csv("results/scifact_ci.csv", index=False)
diff.round(4).to_csv("results/scifact_paired_diff.csv", index=False)
