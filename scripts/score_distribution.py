from rageval.bm25 import BM25Retriever
from rageval.dense import DenseRetriever
from rageval.own_corpus import load_own_corpus

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

corpus, queries, qrels, unanswerable = load_own_corpus()
bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)

def top1(qid_to_text, label):
    print(f"\n--- {label} ---")
    for qid, text in qid_to_text.items():
        d_id, d_score = dense.search(text, 1)[0]
        _, b_score = bm25.search(text, 1)[0]
        hit = ""
        if qid in qrels:
            hit = "  (top1 is labeled relevant)" if d_id in qrels[qid] else ""
        print(f"{qid}: dense_top1={d_score:.3f}  bm25_top1={b_score:.1f}{hit}")
        print(f"      {text[:80]}")

top1(queries, "ANSWERABLE")
top1(unanswerable, "UNANSWERABLE")
