from __future__ import annotations
import json
from pathlib import Path

from .data import Doc


def load_own_corpus(
    proc_dir: str | Path = "data/processed",
    questions_path: str | Path = "data/questions.jsonl",
) -> tuple[list[Doc], dict[str, str], dict[str, set[str]], dict[str, str]]:
    """Returns (corpus, answerable queries, qrels, unanswerable queries)."""
    proc = Path(proc_dir)
    corpus = [
        Doc(c["id"], c["text"])
        for c in map(json.loads, open(proc / "chunks.jsonl", encoding="utf-8"))
    ]
    qrels_raw = json.loads((proc / "qrels.json").read_text(encoding="utf-8"))
    queries, qrels, unanswerable = {}, {}, {}
    for line in open(questions_path, encoding="utf-8"):
        if not line.strip():
            continue
        q = json.loads(line)
        if q["answerable"]:
            queries[q["qid"]] = q["question"]
            qrels[q["qid"]] = set(qrels_raw[q["qid"]])
        else:
            unanswerable[q["qid"]] = q["question"]
    return corpus, queries, qrels, unanswerable
