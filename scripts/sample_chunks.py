import json
import random
import re
from pathlib import Path

PER_PAPER = 8
SEED = 0
OUT = Path("data/processed")


def looks_like_references(t: str) -> bool:
    # many "Journal 12, 345–356 (2019)" style citations or DOIs
    cites = len(re.findall(r"\(\d{4}\)|doi\.org|et al\.", t))
    return cites >= 4


def looks_like_caption(t: str) -> bool:
    head = t[:300]
    return bool(re.search(r"(Extended Data )?(Fig\.|Figure|Table)\s*S?\d+", head)) and (
        "|" in head or head.lower().startswith(("fig", "figure", "table", "extended"))
    )


def alpha_ratio(t: str) -> float:
    return sum(c.isalpha() for c in t) / max(len(t), 1)


def ok(t: str) -> bool:
    return (
        len(t) > 500
        and alpha_ratio(t) > 0.75
        and not looks_like_references(t)
        and not looks_like_caption(t)
    )


chunks = [json.loads(line) for line in open(OUT / "chunks.jsonl", encoding="utf-8")]
by_paper: dict[str, list[dict]] = {}
for c in chunks:
    if ok(c["text"]):
        by_paper.setdefault(c["paper_id"], []).append(c)

rng = random.Random(SEED)
lines = []
for pid, cs in sorted(by_paper.items()):
    picked = rng.sample(cs, min(PER_PAPER, len(cs)))
    print(f"{pid}: {len(cs)} usable chunks, sampled {len(picked)}")
    for c in sorted(picked, key=lambda x: x["start"]):
        lines.append(f"### {c['id']}  (paper: {pid}, chars {c['start']}-{c['end']})\n{c['text']}\n")

(OUT / "candidates.md").write_text("\n".join(lines), encoding="utf-8")
print(f"\nwrote {len(lines)} candidates to {OUT / 'candidates.md'}")
