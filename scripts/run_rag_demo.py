import json
from pathlib import Path

from rageval.bm25 import BM25Retriever
from rageval.dense import DenseRetriever
from rageval.hybrid import HybridRetriever
from rageval.llm import GeminiLLM
from rageval.own_corpus import load_own_corpus
from rageval.rag import RAG

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MIN_SCORE = 0.6  # provisional, NOT calibrated

corpus, queries, qrels, unanswerable = load_own_corpus()
text_of = {d.id: d.text for d in corpus}
bm25 = BM25Retriever(corpus)
dense = DenseRetriever(corpus, query_prefix=QUERY_PREFIX)
hybrid = HybridRetriever(bm25, dense)
llm = GeminiLLM()
rag = RAG(hybrid, lambda q: dense.search(q, 1)[0][1], llm, text_of, min_score=MIN_SCORE)

rows = []
for qid, q in {**queries, **unanswerable}.items():
    r = rag.answer(q)
    gold = qrels.get(qid, set())
    ctx_hit = bool(gold & set(r.retrieved)) if gold else None
    print(f"\n{qid} [{'ANSWERABLE' if qid in queries else 'UNANSWERABLE'}] {q}")
    print(f"  gate={r.gate_score:.3f} reason={r.reason} context_has_gold={ctx_hit} "
          f"valid_cites={r.valid_citations} invalid={r.invalid_citations} uncited={r.uncited} "
          f"latency={r.latency_s:.1f}s")
    print(f"  ANSWER: {r.answer}")
    rows.append({"qid": qid, "answerable": qid in queries, "model": llm.model,
                 "min_score": MIN_SCORE, "context_has_gold": ctx_hit, **r.__dict__})

Path("results").mkdir(exist_ok=True)
with open("results/rag_demo.jsonl", "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
