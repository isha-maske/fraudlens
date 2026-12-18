"""HyperLogLog written from scratch (for learning; production uses Redis PFADD/PFCOUNT).

Estimates the number of DISTINCT items using m small registers.
Idea: hash each item; the position of the first 1-bit is rare when large
(probability 2^-r), so the maximum seen hints at how many distinct items exist.
Standard error ~ 1.04 / sqrt(m). With p=14 (m=16384) error ~0.81% using ~16 KB.
"""
import math

import mmh3


class HyperLogLog:
    def __init__(self, p: int = 14):
        if not 4 <= p <= 18:
            raise ValueError("p must be in [4, 18]")
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, item) -> None:
        x = mmh3.hash64(str(item), signed=False)[0]
        idx = x >> (64 - self.p)                       # first p bits pick the register
        rest = (x << self.p) & ((1 << 64) - 1)         # remaining bits
        rank = 1
        while rank <= 64 - self.p and not (rest & (1 << 63)):
            rank += 1
            rest = (rest << 1) & ((1 << 64) - 1)
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def count(self) -> int:
        z = sum(2.0 ** -r for r in self.registers)
        est = self.alpha * self.m * self.m / z
        zeros = self.registers.count(0)
        if est <= 2.5 * self.m and zeros:              # small-range correction
            est = self.m * math.log(self.m / zeros)
        return int(round(est))

    def merge(self, other: "HyperLogLog") -> None:
        """Union of two sketches = element-wise max of registers."""
        if other.p != self.p:
            raise ValueError("precision mismatch")
        for i, r in enumerate(other.registers):
            if r > self.registers[i]:
                self.registers[i] = r
