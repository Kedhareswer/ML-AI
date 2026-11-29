"""Baselines: unigram and an interpolated Kneser–Ney character n-gram.

The n-gram is the honest bar for the transformers, as exact search is for sys2. Highest order
uses raw counts, lower orders use continuation counts, and the recursion ends in a uniform
distribution over the vocabulary, so every conditional distribution sums to one.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


class Unigram:
    """Add-one unigram over a fixed vocabulary."""

    def __init__(self, text: str, vocab: str):
        counts = Counter(text)
        total = len(text) + len(vocab)
        self.p = {c: (counts[c] + 1) / total for c in vocab}

    def prob(self, history: str, char: str) -> float:
        return self.p[char]


def _discount(counts) -> float:
    n1 = sum(1 for v in counts if v == 1)
    n2 = sum(1 for v in counts if v == 2)
    return n1 / (n1 + 2 * n2) if n1 + 2 * n2 else 0.5


class KneserNey:
    def __init__(self, text: str, order: int, vocab: str):
        if order < 1:
            raise ValueError("Order must be at least 1")
        self.order, self.vocab = order, vocab
        raw = Counter(text[i:i + order] for i in range(len(text) - order + 1))
        # continuation counts: for a string g of length k < order, how many distinct characters precede it
        cont: list[Counter] = [Counter() for _ in range(order)]
        for k in range(1, order):
            seen = {text[i:i + k + 1] for i in range(len(text) - k)}
            for s in seen:
                cont[k][s[1:]] += 1
        self.table = {order: raw, **{k: cont[k] for k in range(1, order)}}
        self.totals: dict[int, defaultdict] = {}
        self.followers: dict[int, defaultdict] = {}
        self.discounts: dict[int, float] = {}
        for k, table in self.table.items():
            totals, followers = defaultdict(int), defaultdict(int)
            for gram, count in table.items():
                totals[gram[:-1]] += count
                followers[gram[:-1]] += 1
            self.totals[k], self.followers[k] = totals, followers
            self.discounts[k] = _discount(table.values())
        self._cache: dict[tuple[int, str], dict[str, float]] = {}

    def _p(self, k: int, history: str, char: str) -> float:
        if k == 0:
            return 1 / len(self.vocab)
        lower = self._p(k - 1, history[1:], char)
        total = self.totals[k].get(history, 0)
        if not total:
            return lower
        d = self.discounts[k]
        count = self.table[k].get(history + char, 0)
        return max(count - d, 0) / total + d * self.followers[k][history] / total * lower

    def prob(self, history: str, char: str) -> float:
        history = history[-(self.order - 1):] if self.order > 1 else ""
        # at the start of a text the history is shorter: use the order it supports
        return self._p(len(history) + 1, history, char)

    def distribution(self, history: str) -> dict[str, float]:
        return {c: self.prob(history, c) for c in self.vocab}


def position_bits(model, text: str, start: int = 1) -> list[float]:
    """−log2 p of each character of text[start:], conditioned on the text before it."""
    return [-math.log2(model.prob(text[max(0, i - 64):i], text[i])) for i in range(start, len(text))]


def bits_per_char(model, text: str, start: int = 1) -> float:
    """Mean −log2 p over text[start:], each character conditioned on everything before it in `text`."""
    bits = position_bits(model, text, start)
    return sum(bits) / len(bits)
