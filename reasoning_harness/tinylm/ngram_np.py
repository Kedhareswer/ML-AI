"""Byte-level interpolated Kneser–Ney in NumPy, for corpora too large for the dict-based `ngram.KneserNey`.

Same estimator as `ngram.KneserNey` (raw counts at the top order, continuation counts below,
discount n1 / (n1 + 2 n2) per order, a uniform base over 256 bytes, and the order a position's
history supports near the start of a chunk). A k-gram is packed into one uint64 (base 256), so
orders are capped at 7: 256**7 fits, and the order-7 context arithmetic never overflows.
Tested position by position against `ngram.KneserNey`.
"""
from __future__ import annotations

import numpy as np

MAX_ORDER = 7
BASE = np.uint64(256)


def gram_codes(x: np.ndarray, k: int) -> np.ndarray:
    """uint64 codes of every k-gram of the byte array x (length len(x) − k + 1)."""
    x = x.astype(np.uint64)
    codes = x[:len(x) - k + 1].copy()
    for j in range(1, k):
        codes = codes * BASE + x[j:len(x) - k + 1 + j]
    return codes


class _Table:
    """Sorted k-gram codes with counts, and per-context totals and follower counts."""

    def __init__(self, grams: np.ndarray, counts: np.ndarray):
        self.grams, self.counts = grams, counts.astype(np.float64)
        contexts = grams // BASE
        self.contexts, inverse = np.unique(contexts, return_inverse=True)
        self.totals = np.bincount(inverse, weights=self.counts)
        self.followers = np.bincount(inverse).astype(np.float64)
        n1, n2 = np.sum(counts == 1), np.sum(counts == 2)
        self.discount = n1 / (n1 + 2 * n2) if n1 + 2 * n2 else 0.5

    @staticmethod
    def _find(keys: np.ndarray, values: np.ndarray, queries: np.ndarray) -> np.ndarray:
        if len(keys) == 0:
            return np.zeros(len(queries))
        index = np.minimum(np.searchsorted(keys, queries), len(keys) - 1)
        return np.where(keys[index] == queries, values[index], 0.0)

    def count(self, grams):
        return self._find(self.grams, self.counts, grams)

    def context(self, contexts):
        return self._find(self.contexts, self.totals, contexts), self._find(self.contexts, self.followers, contexts)


class FastKneserNey:
    def __init__(self, train: np.ndarray, order: int):
        if not 1 <= order <= MAX_ORDER:
            raise ValueError(f"Order must be 1–{MAX_ORDER}")
        self.order = order
        train = np.asarray(train, dtype=np.uint8)
        self.tables: dict[int, _Table] = {}
        grams, counts = np.unique(gram_codes(train, order), return_counts=True)
        self.tables[order] = _Table(grams, counts)
        for k in range(1, order):  # continuation counts: distinct bytes preceding each k-gram
            longer = np.unique(gram_codes(train, k + 1))
            grams, counts = np.unique(longer % (BASE ** np.uint64(k)), return_counts=True)
            self.tables[k] = _Table(grams, counts)

    def nbytes(self) -> int:
        """Memory held by the count tables (what a mixture needs at inference)."""
        return sum(a.nbytes for t in self.tables.values()
                   for a in (t.grams, t.counts, t.contexts, t.totals, t.followers))

    def entries(self) -> int:
        return sum(len(t.grams) for t in self.tables.values())

    def context_counts(self, chunk: np.ndarray) -> np.ndarray:
        """For each scored byte of chunk[1:], how often its top-order context occurred in training (0 when the
        history is shorter than the top order). Used to bucket mixture weights by how much the n-gram knows."""
        y = np.asarray(chunk, dtype=np.uint8)
        positions = np.arange(1, len(y))
        out = np.zeros(len(positions))
        k = self.order
        usable = positions >= k - 1
        if usable.any():
            grams = gram_codes(y, k)[positions[usable] - k + 1]
            out[usable] = self.tables[k].context(grams // BASE)[0]
        return out

    def position_bits(self, chunk: np.ndarray) -> np.ndarray:
        """−log2 p of chunk[1:], each byte conditioned only on earlier bytes of the same chunk."""
        y = np.asarray(chunk, dtype=np.uint8)
        positions = np.arange(1, len(y))
        p = np.full(len(positions), 1 / 256)
        for k in range(1, self.order + 1):
            usable = positions >= k - 1
            if not usable.any():
                break
            ends = positions[usable]
            grams = gram_codes(y, k)[ends - k + 1]
            table = self.tables[k]
            totals, followers = table.context(grams // BASE)
            counts = table.count(grams)
            lower = p[usable]
            safe = np.where(totals > 0, totals, 1)
            mixed = np.maximum(counts - table.discount, 0) / safe + table.discount * followers / safe * lower
            p[usable] = np.where(totals > 0, mixed, lower)
        return -np.log2(p)
