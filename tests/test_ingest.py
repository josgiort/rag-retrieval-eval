from rageval.ingest import clean_text, chunk_text


def test_clean_joins_hyphenation_and_whitespace():
    assert clean_text(["bind-\ning   sites\nof RNA"]) == "binding sites of RNA"


def test_clean_removes_repeated_headers():
    pages = [f"Journal Header\nbody text {i}\n" for i in range(5)]
    out = clean_text(pages)
    assert "Journal Header" not in out and "body text 3" in out


def test_chunk_offsets_match_text():
    text = " ".join(f"word{i}" for i in range(500))
    for s, e, t in chunk_text(text, size=200, overlap=50):
        assert text[s:e] == t


def test_chunks_cover_whole_text_and_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, size=200, overlap=50)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(text)
    for (_, e1, _), (s2, _, _) in zip(chunks, chunks[1:]):
        assert s2 < e1  # consecutive chunks overlap
