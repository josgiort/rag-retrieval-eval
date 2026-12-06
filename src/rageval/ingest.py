from __future__ import annotations
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


@dataclass
class Chunk:
    id: str
    paper_id: str
    text: str
    start: int  # character offsets into the paper's full cleaned text
    end: int


def extract_pages(pdf_path: str | Path) -> list[str]:
    with fitz.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def _drop_repeated_lines(pages: list[str], min_frac: float = 0.4) -> list[str]:
    """Remove short lines (headers/footers) that repeat on many pages."""
    if len(pages) < 4:
        return pages
    counts = Counter()
    for p in pages:
        counts.update({ln.strip() for ln in p.splitlines() if 0 < len(ln.strip()) < 120})
    repeated = {ln for ln, c in counts.items() if c / len(pages) >= min_frac}
    return ["\n".join(ln for ln in p.splitlines() if ln.strip() not in repeated) for p in pages]


def clean_text(pages: list[str]) -> str:
    pages = _drop_repeated_lines(pages)
    text = "\n".join(pages)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join words hyphenated at line breaks
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[tuple[int, int, str]]:
    """Character-window chunks snapped to whitespace. Returns (start, end, chunk_text)
    with text[start:end] == chunk_text."""
    assert 0 <= overlap < size
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind(" ", start + int(size * 0.6), end)
            if cut != -1:
                end = cut
        if text[start:end].strip():
            out.append((start, end, text[start:end]))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start)  # avoid starting mid-word
        if nxt != -1 and nxt < end:
            start = nxt + 1
    return out


def build_chunks(paper_id: str, text: str, size: int = 1000, overlap: int = 200) -> list[Chunk]:
    return [
        Chunk(f"{paper_id}_c{i:03d}", paper_id, t, s, e)
        for i, (s, e, t) in enumerate(chunk_text(text, size, overlap))
    ]
