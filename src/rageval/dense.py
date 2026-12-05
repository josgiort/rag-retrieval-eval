from __future__ import annotations
import hashlib
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from .data import Doc


class DenseRetriever:
    def __init__(
        self,
        docs: list[Doc],
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "",
        max_seq_length: int = 512,
        batch_size: int = 32,
        cache_dir: str = "artifacts",
    ):
        self.ids = [d.id for d in docs]
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = max_seq_length

        key = hashlib.sha1(
            (model_name + str(max_seq_length) + "\x00".join(d.text for d in docs)).encode()
        ).hexdigest()[:16]
        cache = Path(cache_dir) / f"emb_{key}.npy"

        if cache.exists():
            emb = np.load(cache)
        else:
            emb = self.model.encode(
                [d.text for d in docs],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            ).astype("float32")
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)

        self.cache_key = key
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = self.model.encode(
            [self.query_prefix + query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, idx = self.index.search(q, k)
        return [(self.ids[i], float(s)) for i, s in zip(idx[0], scores[0])]
