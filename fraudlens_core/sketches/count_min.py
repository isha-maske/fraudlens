"""Count-Min Sketch + top-k heavy hitters, written from scratch.

Estimates how often each item appears in a stream using fixed memory.
- Never underestimates (collisions only add counts).
- Overestimate <= epsilon * total_count with probability >= 1 - delta.

    width w = ceil(e / epsilon)
    depth d = ceil(ln(1 / delta))
"""
import heapq
import math

import mmh3


class CountMinSketch:
    def __init__(self, epsilon: float = 0.001, delta: float = 0.01):
        self.epsilon = epsilon
        self.delta = delta
        self.w = math.ceil(math.e / epsilon)
        self.d = math.ceil(math.log(1 / delta))
        self.table = [[0] * self.w for _ in range(self.d)]
        self.total = 0

    def _index(self, item: str, row: int) -> int:
        return mmh3.hash(str(item), seed=row, signed=False) % self.w

    def add(self, item, count: int = 1) -> int:
        """Add and return the new estimate (saves a second pass)."""
        self.total += count
        est = None
        for row in range(self.d):
            idx = self._index(item, row)
            self.table[row][idx] += count
            v = self.table[row][idx]
            est = v if est is None else min(est, v)
        return est

    def estimate(self, item) -> int:
        return min(self.table[row][self._index(item, row)] for row in range(self.d))

    def error_bound(self) -> float:
        return self.epsilon * self.total


class HeavyHitters:
    """Tracks the top-k most frequent items using a CMS + a min-heap.

    The heap holds at most k (count, item) pairs; the smallest is at heap[0],
    so deciding whether a new item enters the top-k is O(1) and updating is O(log k).
    """

    def __init__(self, k: int = 20, epsilon: float = 0.0005, delta: float = 0.01):
        self.k = k
        self.cms = CountMinSketch(epsilon, delta)
        self.heap: list[tuple[int, str]] = []
        self.members: dict[str, int] = {}

    def add(self, item) -> None:
        item = str(item)
        est = self.cms.add(item)
        if item in self.members:
            self.members[item] = est
            # Lazy update: rebuild heap entry (k is small, so O(k) is fine).
            self.heap = [(self.members[i], i) for i in self.members]
            heapq.heapify(self.heap)
        elif len(self.heap) < self.k:
            self.members[item] = est
            heapq.heappush(self.heap, (est, item))
        elif est > self.heap[0][0]:
            _, evicted = heapq.heapreplace(self.heap, (est, item))
            del self.members[evicted]
            self.members[item] = est

    def top(self) -> list[tuple[str, int]]:
        return sorted(((i, c) for c, i in self.heap), key=lambda x: -x[1])
