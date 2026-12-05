import json
from pathlib import Path

import pandas as pd

from rageval.ingest import build_chunks, clean_text, extract_pages

PAPERS = Path("data/papers")
OUT = Path("data/processed")
(OUT / "texts").mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(PAPERS / "manifest.csv")
all_chunks, rows = [], []

for r in manifest.itertuples():
    pdf = PAPERS / f"{r.paper_id}.pdf"
    if not pdf.exists():
        print(f"MISSING: {pdf}")
        continue
    pages = extract_pages(pdf)
    text = clean_text(pages)
    (OUT / "texts" / f"{r.paper_id}.txt").write_text(text, encoding="utf-8")
    chunks = build_chunks(r.paper_id, text)
    all_chunks += chunks
    rows.append({"paper_id": r.paper_id, "pages": len(pages), "chars": len(text),
                 "chars_per_page": len(text) // max(len(pages), 1), "chunks": len(chunks)})

with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
    for c in all_chunks:
        f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")

df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(f"\ntotal chunks: {len(all_chunks)}")
low = df[df.chars_per_page < 1500]
if len(low):
    print("\nWARNING: very little text per page (scanned PDF or bad extraction?):")
    print(low.to_string(index=False))
print("\n--- sample chunk ---")
print(all_chunks[len(all_chunks) // 2].text)
