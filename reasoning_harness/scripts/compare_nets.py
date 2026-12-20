"""Compare Arena networks puzzle by puzzle against a reference network.

    python scripts/compare_nets.py data/zip/test.jsonl \
        parent artifacts/arena/zip/weights.pt candidate runs/zip/model/weights.pt

Each network plays every puzzle in neural mode (it picks every move; the rules only block
illegal ones). The first network is the reference. For each other network the script prints
its solve rate, the puzzles only it solves (wins), the puzzles only the reference solves
(losses) and the exact two-sided McNemar p-value on those discordant puzzles.
"""
import argparse
import json

import torch

from arena.nets import load_net
from arena.registry import from_json
from arena.search import solve
from model_workflow import mcnemar


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", help="puzzle JSONL with solutions")
    parser.add_argument("nets", nargs="+", help="name and weights pairs; the first pair is the reference")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    if len(args.nets) < 4 or len(args.nets) % 2:
        parser.error("give at least two name and weights pairs")
    torch.set_num_threads(4)
    with open(args.test, encoding="utf-8") as source:
        puzzles = [from_json(json.loads(line)) for line in source if line.strip()][:args.limit]
    names = args.nets[::2]
    solved = {}
    for name, weights in zip(names, args.nets[1::2]):
        net, _ = load_net(weights)
        solved[name] = [solve(puzzle, net, "neural")["solved"] for puzzle in puzzles]
    reference = names[0]
    print(f"{reference} {sum(solved[reference]) / len(puzzles):.3f} (reference, {len(puzzles)} puzzles)")
    for name in names[1:]:
        wins, losses, p_value = mcnemar(solved[name], solved[reference])
        print(f"{name} {sum(solved[name]) / len(puzzles):.3f} wins={wins} losses={losses} p={p_value:.4f}")


if __name__ == "__main__":
    main()
