"""Dump FEN + NNUE eval for random positions, for ports of the engine to check parity against.

    .venv/Scripts/python scripts/dump_nnue_fixture.py --n 1000 --out parity.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from chess_nnue.net import NNUE  # noqa: E402
from test_chess_nnue import TRAINED, random_positions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--weights", default=str(TRAINED))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nn = NNUE(args.weights)
    rows = [{"fen": b.fen(), "cp": nn.evaluate(b, nn.refresh(b))} for b in random_positions(args.n, seed=args.seed, plies=(2, 120))]
    Path(args.out).write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    print(f"wrote {len(rows)} positions to {args.out}")


if __name__ == "__main__":
    main()
