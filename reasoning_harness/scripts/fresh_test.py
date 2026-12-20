"""Generate a fresh Arena test set that shares no puzzle with the given files.

    python scripts/fresh_test.py zip data/zip/fresh.jsonl data/zip-big/train.jsonl data/zip/test.jsonl

Use it for a final check after tuning against the regular test set. Seeds start at
90,000,000, well clear of build_datasets.py's training (1+) and test (50,000,000+) seeds,
and any puzzle that matches one in the excluded files is skipped.
"""
import argparse
import json

from arena.registry import GENERATORS, from_json, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(GENERATORS))
    parser.add_argument("out")
    parser.add_argument("exclude", nargs="*", help="puzzle JSONL files the new set must not overlap")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=90_000_000)
    args = parser.parse_args()
    seen = set()
    for path in args.exclude:
        with open(path, encoding="utf-8") as source:
            seen.update(identity(from_json(json.loads(line)).to_json()) for line in source if line.strip())
    rows, seed = [], args.seed
    while len(rows) < args.count:
        puzzle, solution = GENERATORS[args.kind](seed)
        key = identity(puzzle.to_json())
        if key not in seen:
            seen.add(key)
            rows.append(dict(puzzle.to_json(), solution=solution, seed=seed))
        seed += 1
    with open(args.out, "x", encoding="utf-8") as output:
        output.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{len(rows)} puzzles, seeds {args.seed}-{seed - 1}")


if __name__ == "__main__":
    main()
