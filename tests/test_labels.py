from rageval.labels import norm, find_all, relevant_chunks


def test_norm_fixes_ligatures_and_spaces():
    assert norm("insuﬃcient   to\nlinearly") == "insufficient to linearly"


def test_find_all():
    assert find_all("abcabc", "bc") == [1, 4]


def test_relevant_chunks_prefers_full_containment():
    chunks = [{"id": "a", "start": 0, "end": 100}, {"id": "b", "start": 80, "end": 180}]
    assert relevant_chunks((85, 95), chunks) == ["a", "b"]  # in the overlap zone
    assert relevant_chunks((10, 20), chunks) == ["a"]
    assert relevant_chunks((90, 120), chunks) == ["b"]
    assert relevant_chunks((70, 120), chunks) == ["a", "b"]  # straddles: fall back to overlap
