"""Resumable training, following sys2's conventions.

The loop matches the video: AdamW (lr 3e-3), batches of random windows of `ctx + 1`
characters, cross-entropy on every position, `torch.manual_seed(seed)` before the model is
built, and `steps` optimizer updates (the video's `range(2001)` is 2,001 updates). Every
step's loss is logged, so gates can average the last steps instead of quoting one batch.
"""
from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .data import as_long_tensor
from .model import Config, TinyLM


def atomic_save(obj, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def train(run, ids: list[int], config: Config, steps: int = 2001, batch_size: int = 32, lr: float = 3e-3,
          seed: int = 0, threads: int = 4, resume: bool = False, save_every: int = 500,
          data_info: dict | None = None, log_every: int = 500) -> dict:
    run = Path(run)
    checkpoint = None
    if resume:
        checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        settings = checkpoint["settings"]
        config = Config(**checkpoint["config"])
        batch_size, lr, seed = settings["batch_size"], settings["lr"], settings["seed"]
    elif run.exists() and any(run.iterdir()):
        raise ValueError(f"Use a fresh run directory: {run}")
    if min(steps, batch_size) < 1 or len(ids) <= config.ctx + 1:
        raise ValueError("Positive settings and more data than one context window are required")
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = TinyLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    data = as_long_tensor(ids)
    settings = {"steps": steps, "batch_size": batch_size, "lr": lr, "seed": seed, "optimizer": "AdamW",
                "objective": "next-character cross-entropy on random windows", "threads": threads,
                "train_characters": len(ids)}
    first = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        first = checkpoint["step"]
        if steps <= first:
            raise ValueError("Total target steps must exceed completed steps")
    else:
        (run / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        (run / "manifest.json").write_text(json.dumps({
            "model": model.info(), "training": settings, "data": data_info or {},
            "torch": torch.__version__, "python": platform.python_version(), "precision": "fp32",
            "characters_seen_target": steps * batch_size * config.ctx,
        }, indent=2))

    def save(step: int) -> None:
        atomic_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run / "weights.pt")
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                     "config": asdict(config), "settings": settings, "rng": torch.get_rng_state()}, run / "last.pt")

    model.train()
    start, completed = time.perf_counter(), first
    try:
        with (run / "metrics.jsonl").open("a" if resume else "w") as log:
            for step in range(first, steps):
                i = torch.randint(len(data) - config.ctx - 1, (batch_size,))
                window = torch.stack([data[j:j + config.ctx + 1] for j in i.tolist()])
                x, y = window[:, :-1], window[:, 1:]
                loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                completed = step + 1
                record = {"step": completed, "loss": float(loss.detach()),"elapsed_seconds": round(time.perf_counter() - start, 3)}
                log.write(json.dumps(record) + "\n")
                if log_every and (completed == 1 or completed % log_every == 0):
                    print(json.dumps(record), flush=True)
                if save_every and completed % save_every == 0:
                    save(completed)
    finally:
        if completed > first:
            save(completed)
    return {**model.info(), "steps": completed, "seconds": round(time.perf_counter() - start, 2)}


def load(run) -> TinyLM:
    run = Path(run)
    model = TinyLM(Config(**json.loads((run / "config.json").read_text())))
    model.load_state_dict(torch.load(run / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval()
