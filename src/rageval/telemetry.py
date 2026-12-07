from __future__ import annotations
import threading
from collections import Counter, deque

import numpy as np


class Telemetry:
    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.latencies: deque = deque(maxlen=window)

    def record(self, latency_s: float, reason: str) -> None:
        with self._lock:
            self.counts["requests"] += 1
            self.counts[f"reason_{reason}"] += 1
            self.latencies.append(latency_s * 1000)

    def record_error(self) -> None:
        with self._lock:
            self.counts["requests"] += 1
            self.counts["errors"] += 1

    def snapshot(self) -> dict:
        with self._lock:
            lat, counts = list(self.latencies), dict(self.counts)
        out: dict = {"counts": counts}
        if lat:
            out["latency_ms"] = {"p50": float(np.percentile(lat, 50)),
                                 "p95": float(np.percentile(lat, 95)), "n": len(lat)}
        return out
