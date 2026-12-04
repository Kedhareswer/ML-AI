"""Train, evaluate and export one of the repository's small models."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def invoke(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    projects = parser.add_subparsers(dest="project", required=True)
    for name in ("sys2", "arena", "docparse", "depth5", "tinylm"):
        project = projects.add_parser(name)
        project.add_argument("--run", required=True, type=Path, help="new workflow directory")
        if name in ("sys2", "arena", "tinylm"):
            project.add_argument("--steps", type=positive, default={"sys2": 1500, "arena": 3000, "tinylm": 2001}[name])
        if name in ("arena", "depth5"):
            project.add_argument("--data", required=True, type=Path, help="training dataset")
        if name == "arena":
            project.add_argument("--test", required=True, type=Path, help="held-out puzzle dataset")
            project.add_argument("--limit", type=positive, default=300, help="maximum test puzzles")
        elif name == "sys2":
            project.add_argument("--mazes", type=positive, default=3000)
            project.add_argument("--count", type=positive, default=100, help="evaluation cases per seed and size")
        elif name == "docparse":
            project.add_argument("--rounds", type=positive, default=4)
        elif name == "depth5":
            project.add_argument("--epochs", type=positive, default=8)
            project.add_argument("--batch", type=positive, default=16384)
            project.add_argument("--limit", type=positive, help="maximum puzzles per evaluation set")
            project.add_argument("--puzzles", type=Path, default=Path("benchmarks/arena/chess"),
                                 help="directory containing test.jsonl and daily.jsonl")
        elif name == "tinylm":
            project.add_argument("--characters", type=positive, help="maximum test characters to score")
    args = parser.parse_args(argv)
    for key in ("data", "test"):
        path = getattr(args, key, None)
        if path is not None and not path.is_file():
            parser.error(f"--{key} file does not exist: {path}")
    if args.project == "arena" and args.data.samefile(args.test):
        parser.error("--test must be separate from the training data")
    if args.project == "tinylm" and args.characters == 1:
        parser.error("--characters must be at least 2 for next-character scoring")
    if args.project == "depth5" and not all((args.puzzles / f"{name}.jsonl").is_file() for name in ("daily", "test")):
        parser.error("--puzzles must contain daily.jsonl and test.jsonl")
    try:
        args.run.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"choose a fresh --run directory: {args.run}")
    model = args.run / "model"
    evaluation = args.run / "eval"
    if args.project == "sys2":
        invoke("sys2.cli", "train-policy", "--run", model, "--steps", args.steps, "--mazes", args.mazes)
        invoke("sys2.cli", "benchmark", "--run", model, "--output", evaluation, "--count", args.count)
        files = ("weights.pt", "config.json", "manifest.json")
    elif args.project == "arena":
        invoke("arena.cli", "train", "--run", model, "--data", args.data, "--steps", args.steps)
        invoke("arena.cli", "bench", "--run", model, "--test", args.test, "--output", evaluation, "--limit", args.limit)
        files = ("weights.pt",)
    elif args.project == "docparse":
        invoke("docparse.cli", "train-ocr", "--run", model, "--rounds", args.rounds)
        invoke("docparse.cli", "bench", "--model", model / "ocr.pt", "--output", evaluation)
        files = ("ocr.pt",)
    elif args.project == "depth5":
        invoke("chess_nnue.train", "--run", model, "--data", args.data, "--epochs", args.epochs, "--batch", args.batch)
        limit = [] if args.limit is None else ["--limit", args.limit]
        invoke("chess_nnue.bench", "puzzles", "--weights", model / "chess.nnue", "--out", evaluation,
               "--ms", 1000, "--puzzles", args.puzzles, *limit)
        files = ("chess.nnue",)
    else:
        from tinylm.bench import transformer_bpc
        from tinylm.data import KEEP, Vocab, pydoc_split
        from tinylm.train import load
        import torch

        invoke("tinylm.cli", "train", "--split", "train", "--run", model, "--steps", args.steps)
        texts, manifest = pydoc_split()
        ids = Vocab("".join(sorted(KEEP))).encode(texts["test"][:args.characters])
        torch.set_num_threads(4)
        report = {"split": manifest, "scored_characters": len(ids) - 1, "bits_per_character": transformer_bpc(load(model), ids)}
        evaluation.mkdir()
        (evaluation / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        files = ("weights.pt", "config.json", "manifest.json")

    archive = args.run / "export.zip"
    pending = archive.with_suffix(".tmp")
    with ZipFile(pending, "x") as bundle:
        for name in files:
            bundle.write(model / name, name)
    pending.rename(archive)
    print(f"Evaluation: {evaluation}\nInference export: {archive}")


if __name__ == "__main__":
    main()
