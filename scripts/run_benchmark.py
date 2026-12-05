import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rageval.bm25 import BM25Retriever
from rageval.data import load_scifact
from rageval.dense import DenseRetriever
from rageval.evaluation import run_queries
from rageval.hybrid import HybridRetriever
from rageval.metrics import evaluate

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--query-prefix", default=QUERY_PREFIX)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--candidates", type=int, default=100)
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args()

    corpus, queries, qrels = load_scifact()
    print(f"docs={len(corpus)} queries={len(queries)}")

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, model_name=args.model, query_prefix=args.query_prefix)
    hybrid = HybridRetriever(bm25, dense, rrf_k=args.rrf_k, candidates=args.candidates)
    methods = {"bm25": bm25, "semantic": dense, "hybrid_rrf": hybrid}

    rows = []
    for name, retriever in methods.items():
        retriever.search("warmup", 10)  # first call is slower; exclude from timing
        results, lat = run_queries(retriever.search, queries, k=10)
        row = {"method": name, **evaluate(results, qrels, k=5),
               "latency_p50_ms": float(np.percentile(lat, 50)),
               "latency_p95_ms": float(np.percentile(lat, 95))}
        rows.append(row)

        if args.wandb:
            import wandb
            wandb.init(project="rag-eval", name=f"scifact-{name}",
                       config={"dataset": "scifact", "method": name, **vars(args),
                               "embedding_cache_key": dense.cache_key})
            wandb.log({k: v for k, v in row.items() if k != "method"})
            wandb.finish()

    df = pd.DataFrame(rows).set_index("method")
    print(df.round(3).to_string())

    out = Path("results")
    out.mkdir(exist_ok=True)
    df.round(4).to_csv(out / "scifact_retrieval.csv")
    (out / "scifact_retrieval_config.json").write_text(
        json.dumps({**vars(args), "n_docs": len(corpus), "embedding_cache_key": dense.cache_key}, indent=2)
    )


if __name__ == "__main__":
    main()
