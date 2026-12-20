"""Train, evaluate and export one of the repository's small models."""
import argparse
import hashlib
import heapq
import json
import math
from pathlib import Path
import shutil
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


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def packaged_models():
    """Read the repo's existing scores without maintaining another registry file."""
    artifacts = Path("artifacts")
    benchmarks = Path("benchmarks")
    arena = benchmarks / "arena/results"

    def read(path):
        return json.loads(path.read_bytes())

    for weights in sorted(artifacts.glob("arena/*/weights.pt")):
        kind = weights.parent.name
        results = arena / kind
        if kind == "chess":
            stats = read(results / "puzzles-report.json")["sets"]["test"]["neural"]
        elif kind == "checkers":
            match = "Trained network (depth 2) vs material engine (depth 2)"
            score = read(results / "games-report.json")[match]["score_pct"] / 100
            yield weights, "match_score", score
            continue
        else:
            stats = read(results / "report.json")["summary"]["neural:trained"]
        yield weights, "neural_rate", stats["solved"] / stats["total"]
    for weights in sorted(artifacts.glob("arena/vision/*.pt")):
        history = read(weights.with_suffix(".json"))["history"]
        yield weights, "synthetic_val_acc", history[-1]["synthetic_val_acc"]
    pinpoint = read(arena / "pinpoint/report.json")["handwritten"]["links_plus_vectors"]
    yield artifacts / "arena/pinpoint", "top1", pinpoint["top1_after_k_clues"][-1] / 100
    maze = read(benchmarks / "policy-v1/primary/report.json")
    yield artifacts / "policy-v1/weights.pt", "greedy_rate", maze["overall"]["greedy"]["success_rate"]
    ocr = read(benchmarks / "docparse/report.json")["lines"]["heldout_fonts_degraded"]
    yield artifacts / "docparse/ocr.pt", "line_exact", ocr["line_exact"]
    chess = read(Path("evidence/chess_nnue/puzzles_nnue_full.json"))
    yield artifacts / "chess_nnue/chess.nnue", "puzzle_rate", puzzle_rate(chess)
    rag = read(benchmarks / "smallrag/report.json")
    yield Path("smallrag/model"), "exact_match", rag["evaluation_top4"]["exact_match_pct"] / 100


def puzzle_rate(report):
    splits = [report["test"], report["daily"]]
    return sum(s["solved"] for s in splits) / sum(s["n"] for s in splits)


def arena_data(args):
    from arena.cli import _rows
    from arena.registry import from_json, identity

    def key(row):
        return identity(from_json(row).to_json())

    tests = _rows(None, str(args.test))
    held_out = {key(row) for row in tests}
    rows = _rows(None, str(args.data))
    if not rows or not held_out or any(key(row) in held_out for row in rows):
        raise SystemExit("Arena requires nonempty, disjoint training and test puzzles")
    if not args.mine_from:
        return args.data

    import torch
    from arena.nets import load_net
    from arena.search import solve

    torch.set_num_threads(2)
    net, info = load_net(args.mine_from)
    if info.get("kind") != rows[0]["kind"]:
        raise SystemExit("Mining weights must match the puzzle kind")
    sample = tests[:args.limit]
    solved = [solve(from_json(row), net, "neural")["solved"] for row in sample]
    save(args.run / "parent.json", {"score": sum(solved) / len(sample), "cases": len(sample), "solved": solved})
    output = args.run / "retrain.jsonl"
    corrections_path = args.run / "corrections.jsonl"
    with output.open("x", encoding="utf-8") as data, corrections_path.open("x", encoding="utf-8") as corrections:
        for row in rows:
            line = json.dumps(row) + "\n"
            data.write(line)
            puzzle = from_json(row)
            if not puzzle.verify(row["solution"]):
                raise SystemExit("Invalid training solution")
            if not solve(puzzle, net, "neural", 2000)["solved"]:
                corrections.write(line)
                data.write(line)
    return output


def grad_run(args):
    command = ["grad", "train", "--local", "--json", "--recipe", "sft",
               "--name", "harness", "--model", args.model, "--dataset", str(args.data.resolve()),
               "--epochs", str(args.epochs)]
    if args.device:
        command.extend(["--device", args.device])
    if args.qlora:
        command.append("--qlora")
    if args.plan:
        command.append("--plan")
    result = subprocess.run(command, cwd=args.run, stdout=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.stdout.decode(errors="replace") or "Grad training failed")
    response = json.loads(result.stdout)
    save(args.run / ("plan.json" if args.plan else "grad.json"), response)
    if args.plan:
        print(json.dumps(response, indent=2))
        return
    artifact = response["data"]["artifact"]
    export = ["grad", "artifacts", "export", artifact, "--output", "model"]
    if args.quant == "none":
        export.extend(["--format", "merged_hf"])
    else:
        export.extend(["--format", "gguf", "--quant", args.quant])
    subprocess.run(export, cwd=args.run, check=True)


def score_grad(args, evaluation):
    directory = args.run / "model"
    if args.quant == "none":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True).eval()

        def predict(messages):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=128)
            return tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    else:
        from llama_cpp import Llama

        model = Llama(model_path=str(directory / "model.gguf"), verbose=False, n_ctx=2048)

        def predict(messages):
            result = model.create_chat_completion(messages=messages, temperature=0, max_tokens=128)
            return result["choices"][0]["message"]["content"]

    correct = total = 0
    with (evaluation / "failures.jsonl").open("x", encoding="utf-8") as failures:
        for row in chat_rows(args.test):
            answer = predict(row[:-1]).strip()
            total += 1
            if answer == row[-1]["content"].strip():
                correct += 1
            else:
                failures.write(json.dumps({"messages": row, "prediction": answer}) + "\n")
    save(evaluation / "report.json", {"exact_match": correct / total, "cases": total})
    return correct / total


def chat_rows(path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages") if isinstance(record, dict) else None
            if (not isinstance(messages, list) or len(messages) < 2
                    or any(not isinstance(m, dict) or not isinstance(m.get("content"), str)
                           or not m["content"].strip() or m.get("role") not in ("system", "user", "assistant")
                           for m in messages)
                    or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant"):
                raise SystemExit(f"{path}:{number}: expected chat messages ending in user and assistant")
            yield messages


def benchmark(args, evaluation):
    if args.project == "grad":
        evaluation.mkdir()
        return "exact_match", score_grad(args, evaluation), digest(args.test)
    if args.project == "depth5":
        report = json.loads((evaluation / "puzzles_nnue_full.json").read_text())
        splits = ("test", "daily")
        cases = {s: digest(args.puzzles / f"{s}.jsonl") for s in splits}
        cases["limit"] = args.limit
        return "puzzle_rate", puzzle_rate(report), cases
    report = json.loads((evaluation / "report.json").read_text(encoding="utf-8"))
    if args.project == "docparse":
        lines = report["lines"]["heldout_fonts_degraded"]
        return "line_exact", lines["line_exact"], lines["cases_sha256"]
    if args.project == "tinylm":
        cases = [report["split"]["sha256"]["test"], report["scored_characters"]]
        return "bits_per_character", report["bits_per_character"], cases

    maze = args.project == "sys2"
    cases = digest(evaluation / "cases.json") if maze else [digest(args.test), args.limit]
    solved = total = 0
    with (evaluation / "records.jsonl").open() as records, (evaluation / "failures.jsonl").open("x") as failures:
        for line in records:
            row = json.loads(line)
            result = row["greedy"] if maze else row["results"]["neural:trained"]
            total += 1
            if result["solved"]:
                solved += 1
            else:
                failures.write(line)
    metric = "greedy_rate" if maze else "neural_rate"
    return metric, solved / total, cases


def mcnemar(candidate, parent):
    """Puzzles only the candidate solves, only the parent solves, and the exact two-sided p-value."""
    wins = sum(c and not p for c, p in zip(candidate, parent))
    losses = sum(p and not c for c, p in zip(candidate, parent))
    total = wins + losses
    tail = sum(math.comb(total, k) for k in range(min(wins, losses) + 1))
    return wins, losses, min(1.0, 2 * tail / 2 ** total) if total else 1.0


def publish(args, files, baseline):
    model = args.run / "model"
    size = sum((model / name).stat().st_size for name in files)
    limit = args.max_mb * 1_000_000
    entry = {
        "project": args.project, "version": args.run.name, "options": vars(args),
        "files_sha256": {str(name): digest(model / name) for name in files}, "bytes": size,
        "status": "rejected", "metric": None, "score": None,
    }
    if hasattr(args, "data"):
        entry["training_sha256"] = digest(args.data)
    if getattr(args, "mine_from", None):
        entry["parent_sha256"] = digest(args.mine_from)
        entry["retrain_sha256"] = digest(args.run / "retrain.jsonl")
    if args.project == "arena":
        info = json.loads((model / "manifest.json").read_text())
        entry["architecture"] = f"GridNet/{info['kind']}"
    else:
        entry["architecture"] = {"sys2": "MovePolicy", "depth5": "NNUE", "tinylm": "TinyLM",
                                 "docparse": "LineOCR"}.get(args.project, getattr(args, "model", None))
    registry = args.run / "workflow.json"

    def reject(reason):
        entry["reason"] = reason
        save(registry, entry)
        raise SystemExit(reason)

    if size > limit:
        reject(f"Model assets exceed {limit} bytes")
    metric, score, cases = benchmark(args, args.run / "eval")
    if not math.isfinite(score):
        reject("Invalid benchmark score")
    entry.update(metric=metric, score=score, cases=cases)
    thresholds = []
    if args.target is not None:
        thresholds.append(args.target)
    if getattr(args, "mine_from", None):
        parent = json.loads((args.run / "parent.json").read_bytes())
        entry["parent_score"] = parent["score"]
        if score <= entry["parent_score"]:
            reject("Candidate did not improve on the mining model")
        if "solved" in parent:
            with (args.run / "eval" / "records.jsonl").open() as records:
                rows = sorted((json.loads(line) for line in records), key=lambda row: row["index"])
            candidate = [row["results"]["neural:trained"]["solved"] for row in rows]
            if len(candidate) != len(parent["solved"]):
                reject("Candidate and mining model were scored on different puzzles")
            wins, losses, p_value = mcnemar(candidate, parent["solved"])
            entry.update(wins=wins, losses=losses, p_value=p_value)
            if p_value >= args.alpha:
                reject(f"Gain over the mining model is not significant ({wins} wins, {losses} losses, p={p_value:.3f})")
    if baseline:
        if baseline["metric"] != metric or baseline["cases"] != cases:
            reject("Baseline metric or evaluation cases differ")
        thresholds.append(baseline["score"])
        entry["baseline_score"] = baseline["score"]
    for threshold in thresholds:
        meets = score <= threshold if metric == "bits_per_character" else score >= threshold
        if not math.isfinite(threshold) or not meets:
            reject(f"{metric} {score} failed threshold {threshold}")

    archive = args.run / "export.zip"
    pending = archive.with_suffix(".tmp")
    try:
        with ZipFile(pending, "x") as bundle:
            for name in files:
                bundle.write(model / name, name)
        entry["bytes"] = pending.stat().st_size
        if entry["bytes"] > limit:
            reject(f"Inference ZIP exceeds {limit} bytes")
        pending.rename(archive)
    finally:
        pending.unlink(missing_ok=True)
    entry["status"] = "accepted"
    save(registry, entry)
    print(f"{metric}: {score}\nInference export: {archive}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    projects = parser.add_subparsers(dest="project", required=True)
    registry = projects.add_parser("list", help="list evaluated runs under a directory")
    registry.add_argument("--root", type=Path, help="restrict listing to workflow runs below this directory")
    for name in ("sys2", "arena", "docparse", "depth5", "tinylm", "grad"):
        project = projects.add_parser(name)
        project.add_argument("--run", required=True, type=Path, help="new workflow directory")
        project.add_argument("--baseline", type=Path, help="previous accepted workflow run on the same test set")
        project.add_argument("--max-mb", type=positive, default=300, help="decimal MB, default 300, at most 1000")
        project.add_argument("--target", type=float, help="minimum score, or maximum bits/character for tinylm")
        if name in ("sys2", "arena", "tinylm"):
            project.add_argument("--steps", type=positive, default={"sys2": 1500, "arena": 3000, "tinylm": 2001}[name])
        if name in ("arena", "depth5", "grad"):
            project.add_argument("--data", required=True, type=Path, help="training dataset")
        if name == "arena":
            project.add_argument("--mine-from", type=Path, help="previous GridNet weights for mining training mistakes")
            project.add_argument("--warm-start", action="store_true", help="fine-tune the --mine-from network instead of training from scratch")
            project.add_argument("--lr", type=float, default=1e-3)
            project.add_argument("--alpha", type=float, default=0.05,
                                 help="significance level a mined candidate must reach against its parent")
            project.add_argument("--test", required=True, type=Path, help="held-out puzzle dataset")
            project.add_argument("--limit", type=positive, default=300, help="maximum test puzzles")
        elif name == "grad":
            project.add_argument("--model", required=True, help="Grad catalog model ID")
            project.add_argument("--test", type=Path, help="held-out chat JSONL, required for training")
            project.add_argument("--plan", action="store_true")
            project.add_argument("--epochs", type=positive, default=1)
            project.add_argument("--device")
            project.add_argument("--qlora", action="store_true")
            project.add_argument("--quant", default="q4_k_m", choices=("none", "q4_k_m", "q5_k_m", "q8_0"))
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
    if args.project == "list":
        if args.root is None and Path("artifacts/policy-v1").is_dir():
            for path, metric, score in packaged_models():
                assets = path.iterdir() if path.is_dir() else [path]
                size = sum(p.stat().st_size for p in assets if p.suffix not in (".md",) and p.name != "manifest.json")
                print(path, "packaged", metric, round(score, 6), size)
        for path in sorted((args.root or Path("runs")).rglob("workflow.json")):
            entry = json.loads(path.read_text(encoding="utf-8"))
            print(path.parent, entry["project"], entry["status"], entry["metric"], entry["score"], entry["bytes"])
        return
    if args.max_mb > 1000:
        parser.error("--max-mb cannot exceed 1000")
    if args.target is not None and (not math.isfinite(args.target) or args.target < 0
                                    or (args.project != "tinylm" and args.target > 1)):
        parser.error("expected a nonnegative target (0 to 1 for success rates)")
    if getattr(args, "warm_start", False) and not args.mine_from:
        parser.error("--warm-start fine-tunes the --mine-from network, so it needs --mine-from")
    if getattr(args, "mine_from", None) and args.mine_from.is_dir():
        args.mine_from = args.mine_from / "weights.pt"
    for key in ("data", "test", "mine_from"):
        path = getattr(args, key, None)
        if path is not None and not path.is_file():
            parser.error(f"--{key} file does not exist: {path}")
    if args.project == "grad":
        if not shutil.which("grad"):
            parser.error("Install the Grad CLI on PATH for local training")
        if not args.plan and not args.test:
            parser.error("Grad training requires --test")
        if not args.plan:
            from importlib.util import find_spec
            if args.quant == "none":
                if not find_spec("transformers"):
                    parser.error("Install transformers to evaluate a merged Hugging Face model")
            elif not find_spec("llama_cpp") or not all(shutil.which(tool) for tool in ("convert_hf_to_gguf.py", "llama-quantize")):
                parser.error("Grad evaluation requires llama-cpp-python and llama.cpp export tools on PATH")
            prompts = {row[-2]["content"].strip() for row in chat_rows(args.test)}
            train = {m["content"].strip() for row in chat_rows(args.data) for m in row if m["role"] == "user"}
            if not train or not prompts or train & prompts:
                parser.error("use nonempty chat datasets with disjoint user prompts")
    if args.project == "arena" and args.data.samefile(args.test):
        parser.error("--test must be separate from the training data")
    if args.project == "tinylm" and args.characters == 1:
        parser.error("--characters must be at least 2 for next-character scoring")
    if args.project == "depth5" and not all((args.puzzles / f"{name}.jsonl").is_file() for name in ("daily", "test")):
        parser.error("--puzzles must contain daily.jsonl and test.jsonl")
    baseline = None
    if args.baseline:
        baseline = json.loads((args.baseline / "workflow.json").read_text(encoding="utf-8"))
        if baseline["project"] != args.project or baseline["status"] != "accepted":
            parser.error("expected an accepted baseline for the same project")
    try:
        args.run.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"choose a fresh --run directory: {args.run}")
    model = args.run / "model"
    evaluation = args.run / "eval"
    if args.project == "grad":
        grad_run(args)
        if args.plan:
            return
        files = sorted(path.relative_to(model) for path in model.rglob("*") if path.is_file())
        if not files or any(path.is_symlink() for path in model.rglob("*")):
            parser.error("Expected a self-contained Grad export")
    elif args.project == "sys2":
        invoke("sys2.cli", "train-policy", "--run", model, "--steps", args.steps, "--mazes", args.mazes)
        invoke("sys2.cli", "benchmark", "--run", model, "--output", evaluation, "--count", args.count)
        files = ("weights.pt", "config.json", "manifest.json")
    elif args.project == "arena":
        init = ("--init", args.mine_from) if args.warm_start else ()
        invoke("arena.cli", "train", "--run", model, "--data", arena_data(args), "--steps", args.steps, "--lr", args.lr, *init)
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
        from tinylm.bench import transformer_position_bits
        from tinylm.data import KEEP, Vocab, pydoc_split
        from tinylm.train import load
        import torch

        invoke("tinylm.cli", "train", "--split", "train", "--run", model, "--steps", args.steps)
        texts, manifest = pydoc_split()
        ids = Vocab("".join(sorted(KEEP))).encode(texts["test"][:args.characters])
        torch.set_num_threads(4)
        bits = transformer_position_bits(load(model), ids)
        report = {"split": manifest, "scored_characters": len(bits), "bits_per_character": sum(bits) / len(bits)}
        evaluation.mkdir()
        with (evaluation / "failures.jsonl").open("x") as failures:
            for i in heapq.nlargest(50, range(len(bits)), key=bits.__getitem__):
                failures.write(json.dumps({"position": i + 1, "bits": bits[i]}) + "\n")
        (evaluation / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        files = ("weights.pt", "config.json", "manifest.json")

    publish(args, files, baseline)


if __name__ == "__main__":
    main()
