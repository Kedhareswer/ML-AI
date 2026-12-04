"""Scoring: held-out bits per character, the video's "real words" score, and diversity.

Every model scores the same characters: positions 1 … len−1 of a held-out text, each
conditioned on the text before it (up to the model's context). The transformer slides a
window so that each scored character sees min(position, ctx) characters of history; with
stride 1 that is exact, never a chunk that starves early positions.
"""
from __future__ import annotations

import math
import re

import torch

from .data import as_long_tensor



def transformer_bpc(model, ids: list[int], stride: int = 1, batch: int = 256) -> float:
    """Mean −log2 p(x_i | x_<i) over i = 1 … len(ids)−1 (see `transformer_position_bits`)."""
    bits = transformer_position_bits(model, ids, stride, batch)
    return sum(bits) / len(bits)


@torch.no_grad()
def transformer_position_bits(model, ids: list[int], stride: int = 1, batch: int = 256) -> list[float]:
    """−log2 p(x_i | x_<i) for i = 1 … len(ids)−1.

    Each window ends at a scored position. With stride s, a window of length ctx scores its last s
    positions, so every scored position has at least ctx − s characters of history (all of it
    near the start of the text). stride=1 gives every position its full available context.
    """
    model.eval()
    ctx = model.config.ctx
    data = as_long_tensor(ids)
    n = len(ids)
    out = torch.empty(n - 1)
    if model.config.context_free:
        logp = torch.log_softmax(model(data[:-1].unsqueeze(0))[0], -1)
        out[:] = -logp.gather(1, data[1:].unsqueeze(1)).squeeze(1)
        return (out / math.log(2)).tolist()
    # Targets 1 … head are scored by one window starting at position 0 (all history available).
    head = min(ctx, n - 1)
    logp = torch.log_softmax(model(data[:head].unsqueeze(0))[0], -1)
    out[:head] = -logp.gather(1, data[1:head + 1].unsqueeze(1)).squeeze(1)
    # Remaining targets in blocks [a, b] of ≤ stride positions. The window is the ctx characters
    # data[b−ctx … b−1]; it predicts data[b−ctx+1 … b], and the last b−a+1 predictions are kept.
    blocks = [(a, min(a + stride - 1, n - 1)) for a in range(head + 1, n, stride)]
    for i in range(0, len(blocks), batch):
        chunk = blocks[i:i + batch]
        x = torch.stack([data[b - ctx:b] for a, b in chunk])
        y = torch.stack([data[b - ctx + 1:b + 1] for a, b in chunk])
        logp = torch.log_softmax(model(x), -1).gather(2, y.unsqueeze(2)).squeeze(2)
        for row, (a, b) in enumerate(chunk):
            out[a - 1:b] = -logp[row, ctx - (b - a + 1):]
    return (out / math.log(2)).tolist()


def novel_positions(train_text: str, text: str, n: int = 32) -> list[bool]:
    """For positions 1 … len−1 of `text`: True when the n-character window ending at (and including) that
    position never occurs in train_text.

    Positions closer than n to the start count as novel only if their shorter prefix is unseen."""
    seen = {train_text[i:i + n] for i in range(len(train_text) - n + 1)}
    return [text[max(0, i - n + 1):i + 1] not in seen if i >= n - 1 else text[:i + 1] not in train_text
            for i in range(1, len(text))]


def word_vocab(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text) if len(w) >= 2}


def real_words(sample: str, vocab: set[str]) -> int:
    """The video's score: share of letters (in a–z runs) that belong to known words of ≥ 2 letters."""
    words = re.findall(r"[a-z]+", sample)
    return round(100 * sum(len(w) for w in words if w in vocab) / max(1, sum(len(w) for w in words)))


def distinct_4grams(sample: str) -> float:
    grams = [sample[i:i + 4] for i in range(len(sample) - 3)]
    return len(set(grams)) / max(1, len(grams))


def page(model, vocab, temperature: float = 0.8, n: int = 396, seed: int = 7, start: str = "the ") -> str:
    """The video's sample page: seed 7, prompt "the ", 396 characters including the prompt."""
    generator = torch.Generator().manual_seed(seed)
    ids = model.generate(vocab.encode(start), n, temperature, generator)
    return vocab.decode(ids)[:n]
