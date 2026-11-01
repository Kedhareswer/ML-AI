"""Stream the Lichess evaluation database (CC0) into a packed training set.

Reads https://database.lichess.org/lichess_db_eval.jsonl.zst over HTTP and
stops after --max-gb compressed bytes or --max-positions kept positions, so the
22 GB file is never stored. Keeps the deepest evaluation's best line, from the
side to move's point of view, and drops positions whose best move is a capture
or promotion (the engine evaluates quiet positions).

    python -m chess_nnue.data --out runs/nnue/data/evals.npz --max-gb 3
"""
import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import zstandard

from .features import pack_fen

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
CLAMP = 3000


class Counted(io.RawIOBase):
    def __init__(self, f):
        self.f, self.n = f, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.f.read(len(b))
        b[: len(data)] = data
        self.n += len(data)
        return len(data)


def label(rec):
    """Return (score from side to move, best move) or None."""
    ev = max(rec["evals"], key=lambda e: e["depth"])
    pv = ev["pvs"][0]
    if "mate" in pv:
        cp = CLAMP if pv["mate"] > 0 else -CLAMP
    else:
        cp = max(-CLAMP, min(CLAMP, pv["cp"]))
    if rec["fen"].split()[1] == "b":
        cp = -cp
    return cp, pv["line"].split()[0] if pv.get("line") else None


def quiet(fen, move):
    if move is None or len(move) > 4:
        return False
    board, _, _, ep = fen.split()[:4]
    rows = board.split("/")
    f, r = ord(move[2]) - 97, int(move[3])
    row = "".join(c if not c.isdigit() else "." * int(c) for c in rows[8 - r])
    return row[f] == "." and move[2:4] != ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gb", type=float, default=3.0)
    ap.add_argument("--max-positions", type=int, default=12_000_000)
    a = ap.parse_args()
    boards = np.zeros((a.max_positions, 32), np.uint8)
    stm = np.zeros(a.max_positions, np.uint8)
    score = np.zeros(a.max_positions, np.int16)
    n = seen = 0
    t0 = time.time()
    raw = Counted(urllib.request.urlopen(URL))
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
    limit = int(a.max_gb * 1e9)
    for line in text:
        seen += 1
        rec = json.loads(line)
        cp, move = label(rec)
        if quiet(rec["fen"], move):
            boards[n], stm[n] = pack_fen(rec["fen"])
            score[n] = cp
            n += 1
        if n == a.max_positions or raw.n >= limit:
            break
        if seen % 1_000_000 == 0:
            print(f"{seen:,} read, {n:,} kept, {raw.n / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, boards=boards[:n], stm=stm[:n], score=score[:n])
    print(f"done: {seen:,} read, {n:,} kept, {raw.n / 1e9:.2f} GB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
