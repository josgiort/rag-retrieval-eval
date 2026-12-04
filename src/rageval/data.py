from __future__ import annotations
from dataclasses import dataclass
from datasets import load_dataset


@dataclass
class Doc:
    id: str
    text: str


def load_scifact() -> tuple[list[Doc], dict[str, str], dict[str, set[str]]]:
    """Returns (corpus, queries {qid: text}, qrels {qid: {doc_id}}) for the test split."""
    corpus_ds = load_dataset("BeIR/scifact", "corpus")["corpus"]
    queries_ds = load_dataset("BeIR/scifact", "queries")["queries"]
    qrels_ds = load_dataset("BeIR/scifact-qrels")["test"]

    corpus = [Doc(r["_id"], f'{r["title"]}. {r["text"]}'.strip()) for r in corpus_ds]

    qrels: dict[str, set[str]] = {}
    for r in qrels_ds:
        if r["score"] > 0:
            qrels.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))

    queries = {str(r["_id"]): r["text"] for r in queries_ds if str(r["_id"]) in qrels}
    return corpus, queries, qrels
