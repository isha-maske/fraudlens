"""Bloom filter written from scratch.

Answers "have I seen this item?" using very little memory.
- False positives: possible (rate ~ p)
- False negatives: impossible
- Deletion: not supported (rebuild the filter instead, or use a counting Bloom filter)

Optimal size for n items and false-positive rate p:
    m = -n * ln(p) / (ln 2)^2      (bits)
    k = (m / n) * ln 2             (hash functions)
"""
import math

import mmh3


class BloomFilter:
    def __init__(self, expected_items: int, fp_rate: float = 0.01):
        if expected_items <= 0 or not 0 < fp_rate < 1:
            raise ValueError("expected_items > 0 and 0 < fp_rate < 1 required")
        self.n = expected_items
        self.p = fp_rate
        self.m = math.ceil(-expected_items * math.log(fp_rate) / (math.log(2) ** 2))
        self.k = max(1, round(self.m / expected_items * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)
        self.count = 0

    def _positions(self, item: str):
        # Kirsch-Mitzenmacher double hashing: k positions from 2 hashes.
        h1, h2 = mmh3.hash64(str(item), signed=False)
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item) -> None:
        for pos in self._positions(item):
            self.bits[pos >> 3] |= 1 << (pos & 7)
        self.count += 1

    def __contains__(self, item) -> bool:
        return all(self.bits[pos >> 3] & (1 << (pos & 7)) for pos in self._positions(item))

    def expected_fp_rate(self) -> float:
        """Theoretical FP rate after `count` insertions: (1 - e^(-kn/m))^k."""
        return (1 - math.exp(-self.k * self.count / self.m)) ** self.k

    def memory_bytes(self) -> int:
        return len(self.bits)
