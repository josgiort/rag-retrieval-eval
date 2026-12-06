from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def load_questions(path: str | Path) -> list[dict]:
    qs = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            qs.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} line {n}: {e}") from e
    return qs


def find_all(text: str, needle: str) -> list[int]:
    out, i = [], text.find(needle)
    while i != -1:
        out.append(i)
        i = text.find(needle, i + 1)
    return out


def relevant_chunks(span: tuple[int, int], chunks: list[dict]) -> list[str]:
    """Chunks that fully contain the evidence span; if none does
    (evidence straddles a boundary), chunks that overlap it."""
    s, e = span
    full = [c["id"] for c in chunks if c["start"] <= s and e <= c["end"]]
    if full:
        return full
    return [c["id"] for c in chunks if c["start"] < e and s < c["end"]]
