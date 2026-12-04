"""A causal character transformer, configurable from the video's 0.35 M model upward.

The video's model uses PyTorch's TransformerEncoder with a causal mask, learned token and
position embeddings, pre-norm layers, no final norm and a linear head. Using the same
components gives exactly the same parameter count (345,725 for 29 tokens), so M0 reproduces
the architecture rather than approximating it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int
    ctx: int = 48
    dim: int = 96
    heads: int = 4
    layers: int = 3
    ffn: int = 0          # 0 means 4 × dim
    dropout: float = 0.0
    context_free: bool = False  # the video's ablation: embedding → linear, sees one character

    @property
    def ffn_size(self) -> int:
        return self.ffn or 4 * self.dim


PRESETS = {
    "t0": dict(ctx=48, dim=96, heads=4, layers=3),
    "ablation": dict(ctx=48, dim=96, context_free=True),
    "t1": dict(ctx=128, dim=128, heads=4, layers=4),
}


class TinyLM(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.tok = nn.Embedding(config.vocab, config.dim)
        if not config.context_free:
            self.pos = nn.Embedding(config.ctx, config.dim)
            layer = nn.TransformerEncoderLayer(config.dim, config.heads, config.ffn_size, dropout=config.dropout,
                                               batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.out = nn.Linear(config.dim, config.vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, length ≤ ctx) token ids → logits (batch, length, vocab)."""
        if self.config.context_free:
            return self.out(self.tok(x))
        n = x.shape[1]
        if n > self.config.ctx:
            raise ValueError(f"Sequence length {n} exceeds the context of {self.config.ctx}")
        h = self.tok(x) + self.pos(torch.arange(n, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=x.device)
        return self.out(self.blocks(h, mask=mask, is_causal=True))

    def parameters_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def info(self) -> dict:
        return {"config": asdict(self.config), "parameters": self.parameters_count()}

    @torch.no_grad()
    def generate(self, ids: list[int], n: int, temperature: float = 0.8, generator: torch.Generator | None = None) -> list[int]:
        """Temperature sampling from the last `ctx` ids, as in the video (no top-k or top-p)."""
        ids = list(ids)
        for _ in range(n):
            x = torch.tensor([ids[-self.config.ctx:]])
            scores = self(x)[0, -1]
            probs = torch.softmax(scores / temperature, 0)
            ids.append(int(torch.multinomial(probs, 1, generator=generator)))
        return ids
