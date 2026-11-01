"""Train the NNUE on packed Lichess evaluations and export the quantized weights.

    python -m chess_nnue.train --data runs/nnue/data/evals.npz --run runs/nnue/v1 --epochs 8

The feature transformer is trained as king-bucketed weights plus a shared
768-row "factor" table (helps rare buckets learn); export merges the two.
Loss: MSE between sigmoid(output) and sigmoid(centipawns / 400). The last 1% of
the file (a contiguous block, so no near-duplicate positions leak) is held out;
the exported weights are the checkpoint with the lowest held-out loss.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import net
from .features import N_FEATURES, batch_features, unpack


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = nn.EmbeddingBag(N_FEATURES, net.FT, mode="sum")
        self.factor = nn.EmbeddingBag(768, net.FT, mode="sum")
        self.ft_b = nn.Parameter(torch.full((net.FT,), 0.1))
        nn.init.normal_(self.ft.weight, 0, 0.02)
        nn.init.normal_(self.factor.weight, 0, 0.04)
        self.l1 = nn.Linear(2 * net.FT, net.L1)
        self.l2 = nn.Linear(net.L1, net.L2)
        self.out = nn.Linear(net.L2, 1)

    def acc(self, idx, off):
        return self.ft(idx, off) + self.factor(idx % 768, off) + self.ft_b

    def forward(self, us, them, off):
        x = torch.cat((self.acc(us, off), self.acc(them, off)), 1).clamp(0, 1).square()
        h = self.l1(x).clamp(0, 1)
        h = self.l2(h).clamp(0, 1)
        return self.out(h).squeeze(1)

    def export(self, path):
        q = lambda t: np.round(t.detach().numpy() * net.QA)
        w = self.ft.weight.detach().numpy().reshape(-1, 768, net.FT) + self.factor.weight.detach().numpy()
        ft_w = np.round(w.reshape(N_FEATURES, net.FT) * net.QA)
        assert np.abs(ft_w).max() < 32767, "feature weights overflow int16"
        net.save(path, {
            "ft_w": ft_w.astype(np.int16), "ft_b": q(self.ft_b).astype(np.int16),
            "w1": self.l1.weight.detach().numpy(), "b1": self.l1.bias.detach().numpy(),
            "w2": self.l2.weight.detach().numpy(), "b2": self.l2.bias.detach().numpy(),
            "w3": self.out.weight.detach().numpy()[0], "b3": self.out.bias.detach().numpy(),
        })


def make_batch(boards, stm, score, idx):
    us, them, off = batch_features(unpack(boards[idx]), stm[idx])
    target = torch.sigmoid(torch.from_numpy(score[idx].astype(np.float32)) / net.SCALE)
    return torch.from_numpy(us), torch.from_numpy(them), torch.from_numpy(off), target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    d = np.load(a.data)
    boards, stm, score = d["boards"], d["stm"], d["score"]
    n_val = min(100_000, len(score) // 100)
    n_train = len(score) - n_val
    val = make_batch(boards, stm, score, np.arange(n_train, len(score)))
    steps = int(a.epochs * n_train / a.batch)
    model = Model()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    perm, pos = rng.permutation(n_train), 0
    log = open(run / "metrics.jsonl", "w")
    best, best_step = float("inf"), 0
    t0 = time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, step / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        if pos + a.batch > n_train:
            perm, pos = rng.permutation(n_train), 0
        us, them, off, target = make_batch(boards, stm, score, perm[pos:pos + a.batch])
        pos += a.batch
        loss = (torch.sigmoid(model(us, them, off)) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == steps:
            with torch.no_grad():
                pv = torch.sigmoid(model(*val[:3]))
                vloss = (pv - val[3]).square().mean().item()
            row = {"step": step, "loss": round(loss.item(), 6), "val_loss": round(vloss, 6),
                   "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0)}
            if vloss < best:  # keep the checkpoint with the lowest held-out loss
                best, best_step = vloss, step
                model.export(run / "chess.nnue")
                torch.save(model.state_dict(), run / "model.pt")
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
    json.dump({"positions": int(len(score)), "train": int(n_train), "val": int(n_val), "steps": steps,
               "best_step": best_step, "best_val_loss": round(best, 6),
               "batch": a.batch, "epochs": a.epochs, "lr": a.lr, "seconds": round(time.time() - t0)},
              open(run / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
