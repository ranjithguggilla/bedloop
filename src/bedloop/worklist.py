"""Daily call list: the top k discharges by risk, kept with a bounded min-heap.

The care team can phone a fixed number of patients a day. A min-heap of size k keeps the best k
seen so far, so a stream of discharges costs O(n log k) time and O(k) memory, and the list can be
read at any point in the day without sorting everything.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class TopK:
    """Keep the ``k`` highest-scoring items seen so far."""

    def __init__(self, k: int):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self._heap: list[tuple[float, int, object]] = []
        self._counter = 0  # tie-break so payloads are never compared

    def push(self, score: float, item: object) -> None:
        entry = (float(score), -self._counter, item)
        self._counter += 1
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
        elif entry > self._heap[0]:
            heapq.heapreplace(self._heap, entry)

    def ranked(self) -> list[tuple[float, object]]:
        """Highest score first. Equal scores keep arrival order."""
        ordered = sorted(self._heap, key=lambda e: (-e[0], -e[1]))
        return [(s, item) for s, _, item in ordered]

    def __len__(self) -> int:
        return len(self._heap)


def daily_list(scored: Iterable[tuple[float, object]], k: int) -> list[tuple[float, object]]:
    top = TopK(k)
    for score, item in scored:
        top.push(score, item)
    return top.ranked()
