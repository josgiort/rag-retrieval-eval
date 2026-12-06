import sys

from rageval.bm25 import BM25Retriever
from rageval.dense import DenseRetriever
from rageval.hybrid import HybridRetriever
from rageval.own_corpus import load_own_corpus

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
qid = sys.argv[1]

corpus, queries, qrels, _ = load_own_corpus()
text_of = {d.id: d.text for d in corpus}
bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)
hybrid = HybridRetriever(bm25, dense)

print(f"QUESTION: {queries[qid]}")
print(f"LABELED RELEVANT: {sorted(qrels[qid])}\n")
for name, r in {"bm25": bm25, "semantic": dense, "hybrid": hybrid}.items():
    print(f"=== {name} top-3 ===")
    for doc_id, _ in r.search(queries[qid], 3):
        mark = "  <-- LABELED" if doc_id in qrels[qid] else ""
        print(f"[{doc_id}]{mark}\n{text_of[doc_id][:600]}\n")
