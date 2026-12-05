from __future__ import annotations
import time
from typing import Callable


def run_queries(
    search_fn: Callable[[str, int], list[tuple[str, float]]],
    queries: dict[str, str],
    k: int = 10,
) -> tuple[dict[str, list[str]], list[float]]:
    """Returns ({qid: ranked doc ids}, per-query latencies in ms)."""
    results, latencies = {}, []
    for qid, text in queries.items():
        t0 = time.perf_counter()
        hits = search_fn(text, k)
        latencies.append((time.perf_counter() - t0) * 1000)
        results[qid] = [d for d, _ in hits]
    return results, latencies
