from __future__ import annotations
import numpy as np
from .metrics import recall_at_k, precision_at_k, reciprocal_rank


def per_query_metrics(
    results: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 5
) -> dict[str, np.ndarray]:
    qids = [q for q in results if qrels.get(q)]
    return {
        f"recall@{k}": np.array([recall_at_k(results[q], qrels[q], k) for q in qids]),
        f"precision@{k}": np.array([precision_at_k(results[q], qrels[q], k) for q in qids]),
        "mrr": np.array([reciprocal_rank(results[q], qrels[q]) for q in qids]),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """CI for mean(a - b) over the same queries. If the CI excludes 0, the
    difference is unlikely to be query-sampling noise."""
    diff = a - b
    lo, hi = bootstrap_ci(diff, n_boot, seed)
    return {"mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi}
