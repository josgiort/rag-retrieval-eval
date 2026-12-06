import json
import sys
from pathlib import Path

from rageval.labels import find_all, load_questions, norm, relevant_chunks

PROC = Path("data/processed")
qs = load_questions("data/questions.jsonl")
chunks = [json.loads(l) for l in open(PROC / "chunks.jsonl", encoding="utf-8")]
by_paper: dict[str, list[dict]] = {}
for c in chunks:
    by_paper.setdefault(c["paper_id"], []).append(c)
texts = {p: (PROC / "texts" / f"{p}.txt").read_text(encoding="utf-8") for p in by_paper}

errors, warns, qrels, seen = [], [], {}, set()
for q in qs:
    qid = q.get("qid", "?")
    if qid in seen:
        errors.append(f"{qid}: duplicate qid")
    seen.add(qid)
    for f in ("qid", "question", "answerable", "source"):
        if f not in q:
            errors.append(f"{qid}: missing field '{f}'")
    if not q.get("answerable", True):
        qrels[qid] = []
        continue
    pid, ev = q.get("paper_id"), norm(q.get("evidence") or "")
    if pid not in texts or not ev:
        errors.append(f"{qid}: needs a valid paper_id and evidence")
        continue
    hits = find_all(texts[pid], ev)
    if not hits:
        errors.append(f"{qid}: evidence NOT found in {pid}.txt (copy it from data/processed/texts/)")
        continue
    if len(hits) > 1:
        warns.append(f"{qid}: evidence appears {len(hits)} times in {pid}")
    elsewhere = [p for p, t in texts.items() if p != pid and ev in t]
    if elsewhere:
        warns.append(f"{qid}: same evidence also in {elsewhere}")
    if not 40 <= len(ev) <= 300:
        warns.append(f"{qid}: evidence length {len(ev)} chars (aim for 40-300)")
    rel = relevant_chunks((hits[0], hits[0] + len(ev)), by_paper[pid])
    if len(rel) > 3:
        warns.append(f"{qid}: {len(rel)} relevant chunks (unexpected)")
    qrels[qid] = rel
    print(f"{qid} {pid} -> {rel}")

print(f"\n{len(qs)} questions, {sum(1 for q in qs if q.get('answerable', True))} answerable")
for w in warns:
    print("WARN ", w)
for e in errors:
    print("ERROR", e)
if errors:
    sys.exit(1)
(PROC / "qrels.json").write_text(json.dumps(qrels, indent=1), encoding="utf-8")
print("wrote data/processed/qrels.json")
