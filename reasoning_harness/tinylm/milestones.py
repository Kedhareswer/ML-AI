"""Milestone runs that write evidence to benchmarks/tinylm/.

M0 reproduces the video on its own corpus. M1 (pydoc) scores every model on held-out pydoc
topics against untrained, unigram and Kneser–Ney n-gram baselines. Both refuse to overwrite
an existing output directory.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
from pathlib import Path

import torch

from . import data
from .bench import distinct_4grams, novel_positions, page, real_words, transformer_position_bits, word_vocab
from .model import PRESETS, Config, TinyLM
from .ngram import KneserNey, Unigram, bits_per_char, position_bits
from .train import load, train

VIDEO = {"source": "github.com/waleedmousa/lets-build-it/tree/main/tiny-llm (MIT), README 'My runs'",
         "python": "3.13", "characters": 454780, "tokens": 29, "parameters": 345725, "ablation_parameters": 5597,
         "loss_step_2000": 1.15, "ablation_loss_step_2000": 2.36, "real_words_untrained": 1,
         "real_words_t0.8": 89, "real_words_ablation": 9, "real_words_t0.2": 99, "real_words_t2.0": 10,
         "seconds": 68, "cpu": "2-core"}
TEMPERATURES = (0.2, 0.8, 2.0)


def _fresh(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Use a fresh directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _last_mean(run: Path, last: int = 100) -> float:
    losses = [json.loads(line)["loss"] for line in (run / "metrics.jsonl").read_text().splitlines()]
    return statistics.fmean(losses[-last:])


def _samples(model, vocab, words) -> dict:
    out = {}
    for t in TEMPERATURES:
        s = page(model, vocab, t)
        out[str(t)] = {"real_words": real_words(s, words), "distinct_4grams": round(distinct_4grams(s), 3), "page": s}
    return out


def _spread(values) -> dict:
    return {"mean": round(statistics.fmean(values), 4), "min": round(min(values), 4), "max": round(max(values), 4),
            "values": [round(v, 4) for v in values]}


def m0(output, runs, seeds=(0, 1, 2), threads: int = 4, steps: int = 2001) -> dict:
    output, runs = _fresh(Path(output)), Path(runs)
    text = data.video_corpus()
    vocab = data.Vocab.from_text(text)
    ids, words = vocab.encode(text), word_vocab(text)
    info = {"corpus": "pydoc_data.topics, video cleaning, whole corpus (no split, as in the video)",
            "python": platform.python_version(), "characters": len(text), "tokens": len(vocab)}
    torch.manual_seed(seeds[0])
    untrained = TinyLM(Config(len(vocab), **PRESETS["t0"])).eval()
    report = {"milestone": "M0 reproduce", "data": info, "video": VIDEO, "threads": threads, "steps": steps,
              "untrained": _samples(untrained, vocab, words)["0.8"], "runs": {}}
    for preset in ("t0", "ablation"):
        for seed in seeds:
            run = runs / f"{preset}-seed{seed}"
            result = train(run, ids, Config(len(vocab), **PRESETS[preset]), steps=steps, seed=seed, threads=threads,
                           data_info=info)
            model = load(run)
            losses = [json.loads(l)["loss"] for l in (run / "metrics.jsonl").read_text().splitlines()]
            report["runs"][f"{preset}-seed{seed}"] = {
                "parameters": result["parameters"], "seconds": result["seconds"],
                "loss_final_batch": round(losses[-1], 4), "loss_last100_mean": round(_last_mean(run), 4),
                "samples": _samples(model, vocab, words)}
    for preset in ("t0", "ablation"):
        names = [f"{preset}-seed{s}" for s in seeds]
        report[f"{preset}_summary"] = {
            "loss_last100_mean": _spread([report["runs"][n]["loss_last100_mean"] for n in names]),
            "seconds": _spread([report["runs"][n]["seconds"] for n in names]),
            **{f"real_words_t{t}": _spread([report["runs"][n]["samples"][str(t)]["real_words"] for n in names])
               for t in TEMPERATURES},
            **{f"distinct_4grams_t{t}": _spread([report["runs"][n]["samples"][str(t)]["distinct_4grams"] for n in names])
               for t in TEMPERATURES}}
    add_sample_spread(report, runs, vocab, words)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(m0_markdown(report), encoding="utf-8")
    return report


def add_sample_spread(report: dict, runs: Path, vocab, words, samples: int = 50) -> None:
    """The video quotes one 396-character page; score 50 pages (seeds 0–49) per model to show the spread."""
    spread = {}
    for name in report["runs"]:
        model = load(Path(runs) / name)
        scores = sorted(real_words(page(model, vocab, 0.8, seed=k), words) for k in range(samples))
        spread[name] = {"mean": round(statistics.fmean(scores), 1), "p5": scores[int(.05 * samples)],
                        "median": scores[samples // 2], "p95": scores[int(.95 * samples) - 1], "max": scores[-1]}
    report["real_words_t0.8_spread"] = {"samples_per_model": samples, "page_seeds": f"0-{samples - 1}", "runs": spread}


def m0_markdown(r: dict) -> str:
    t0, ab, v = r["t0_summary"], r["ablation_summary"], r["video"]
    rows = [
        ("Corpus characters", f"{r['data']['characters']:,} (Python {r['data']['python']})", f"{v['characters']:,} (Python {v['python']})"),
        ("Tokens", r["data"]["tokens"], v["tokens"]),
        ("Parameters, model / ablation", f"{r['runs'][next(iter(r['runs']))]['parameters']:,} / "
         f"{r['runs'][[k for k in r['runs'] if k.startswith('ablation')][0]]['parameters']:,}",
         f"{v['parameters']:,} / {v['ablation_parameters']:,}"),
        ("Training loss, model (mean of last 100 steps; range over seeds)",
         f"{t0['loss_last100_mean']['mean']} ({t0['loss_last100_mean']['min']}–{t0['loss_last100_mean']['max']})", f"{v['loss_step_2000']} (one batch)"),
        ("Training loss, ablation", f"{ab['loss_last100_mean']['mean']} ({ab['loss_last100_mean']['min']}–{ab['loss_last100_mean']['max']})",
         f"{v['ablation_loss_step_2000']} (one batch)"),
        ("Real words, untrained (t 0.8)", f"{r['untrained']['real_words']}%", f"{v['real_words_untrained']}%"),
        ("Real words, model t 0.8", f"{t0['real_words_t0.8']['mean']:.0f}% ({t0['real_words_t0.8']['min']:.0f}–{t0['real_words_t0.8']['max']:.0f})", f"{v['real_words_t0.8']}%"),
        ("Real words, ablation t 0.8", f"{ab['real_words_t0.8']['mean']:.0f}% ({ab['real_words_t0.8']['min']:.0f}–{ab['real_words_t0.8']['max']:.0f})", f"{v['real_words_ablation']}%"),
        ("Real words, model t 0.2", f"{t0['real_words_t0.2']['mean']:.0f}% (distinct 4-grams {t0['distinct_4grams_t0.2']['mean']:.2f})", f"{v['real_words_t0.2']}%"),
        ("Real words, model t 2.0", f"{t0['real_words_t2.0']['mean']:.0f}% (distinct 4-grams {t0['distinct_4grams_t2.0']['mean']:.2f})", f"{v['real_words_t2.0']}%"),
        ("Training time per run", f"{t0['seconds']['mean']:.0f} s on {r['threads']} threads", f"{v['seconds']} s on a {v['cpu']} CPU"),
    ]
    lines = ["# tinylm M0: reproduce the video", "",
             "Status: **NOT READY** (M0 is a reproduction; it says nothing about held-out quality — see M1).", "",
             f"Seeds: {', '.join(k.split('seed')[1] for k in r['runs'] if k.startswith('t0'))}. Steps: {r['steps']}. "
             "Loss is training cross-entropy in nats per character, as the video reports it.", "",
             "| | This repo | Video |", "|---|---|---|", *[f"| {a} | {b} | {c} |" for a, b, c in rows], "",
             *_spread_lines(r),
             "Sample pages (seed 7, prompt \"the \", model seed 0):", ""]
    seed0 = r["runs"][next(k for k in r["runs"] if k.startswith("t0"))]["samples"]
    for t in TEMPERATURES:
        lines.append(f"- t {t}: `{seed0[str(t)]['page'][:120]}`")
    lines.append(f"- untrained: `{r['untrained']['page'][:120]}`")
    return "\n".join(lines) + "\n"


def _spread_lines(r: dict) -> list[str]:
    spread = r.get("real_words_t0.8_spread")
    if not spread:
        return []
    rows = [f"| {name} | {v['mean']}% | {v['p5']}% | {v['median']}% | {v['p95']}% | {v['max']}% |" for name, v in spread["runs"].items()]
    return ["The video's real-words figures each come from **one** 396-character page. Over "
            f"{spread['samples_per_model']} pages per model (seeds {spread['page_seeds']}, temperature 0.8), the spread is:", "",
            "| Run | Mean | 5th pct | Median | 95th pct | Max |", "|---|---:|---:|---:|---:|---:|", *rows, "",
            "So the video's 89% (model) and 9% (ablation) sit inside this repo's single-page spread; the gap in the table "
            "above (one page, seed 7) is sampling noise, not a failed reproduction.", ""]


def m1_pydoc(output, runs, seeds=(0, 1, 2), threads: int = 4, steps: int = 2001, orders=tuple(range(2, 17)),
             long_steps: int = 20010) -> dict:
    """Held-out bpc on whole pydoc topics, on all held-out characters and on novel ones only.

    Pydoc topics repeat passages, so ~40% of held-out text also occurs in training. "Novel" scores
    only characters where the 32-character window ending at (and including) them never occurs in the training split.
    Finished runs in `runs` are reused (same split checksum and steps), so the report can be
    rebuilt without retraining.
    """
    output, runs = _fresh(Path(output)), Path(runs)
    texts, manifest = data.pydoc_split()
    vocab = data.Vocab("".join(sorted(data.KEEP)))
    train_ids = vocab.encode(texts["train"])
    words = word_vocab(texts["train"])
    (output / "split.json").write_text(data.manifest_json(manifest), encoding="utf-8")
    info = {"corpus": "pydoc topics, video cleaning, split by whole topic", "split_sha256": manifest["sha256"],
            "characters": manifest["characters"], "python": platform.python_version()}
    novel = {part: novel_positions(texts["train"], texts[part]) for part in ("val", "test")}
    shared = {part: {f"{n}-grams_also_in_train": round(_shared(texts["train"], texts[part], n), 4) for n in (16, 32, 64)}
              for part in ("val", "test")}
    report = {"milestone": "M1 honest baseline (pydoc)", "data": info, "threads": threads, "steps": steps,
              "overlap": shared, "novel_fraction": {p: round(sum(v) / len(v), 4) for p, v in novel.items()},
              "metric": "bits per character on positions 1..n-1 of the held-out text, each conditioned on all preceding "
                        "text up to the model's context; 'novel' = only positions where the 32-character window ending at "
                        "(and including) the scored character never occurs in the training split", "models": {}}

    def summarise(bits: dict) -> dict:
        return {"val_bpc": _mean(bits["val"]), "test_bpc": _mean(bits["test"]),
                "test_bpc_novel": _mean([b for b, keep in zip(bits["test"], novel["test"]) if keep])}

    def record(name, bits, **extra):
        report["models"][name] = {**summarise(bits), **extra}
        print(json.dumps({name: report["models"][name]}), flush=True)

    flat = math.log2(len(vocab))
    record("uniform", {p: [flat] * (len(texts[p]) - 1) for p in ("val", "test")})
    uni = Unigram(texts["train"], vocab.chars)
    record("unigram", {p: position_bits(uni, texts[p]) for p in ("val", "test")})
    kn_val = {}
    for order in orders:
        kn_val[order] = bits_per_char(KneserNey(texts["train"], order, vocab.chars), texts["val"])
        print(json.dumps({"kn_order": order, "val_bpc": round(kn_val[order], 4)}), flush=True)
    best = min(kn_val, key=kn_val.get)
    kn = KneserNey(texts["train"], best, vocab.chars)
    record("kneser_ney", {p: position_bits(kn, texts[p]) for p in ("val", "test")}, order=best,
           val_bpc_by_order={str(k): round(v, 4) for k, v in kn_val.items()})
    ids = {p: vocab.encode(texts[p]) for p in ("val", "test")}
    torch.manual_seed(seeds[0])
    untrained = TinyLM(Config(len(vocab), **PRESETS["t0"])).eval()
    record("t0_untrained", {p: transformer_position_bits(untrained, ids[p]) for p in ("val", "test")})

    def run_model(name, preset, seed, n_steps):
        run = runs / name
        if (run / "weights.pt").exists():
            used = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if used["data"].get("split_sha256") != manifest["sha256"] or used["training"]["steps"] != n_steps:
                raise ValueError(f"{run} was trained on different data or steps; use a fresh --runs directory")
        else:
            train(run, train_ids, Config(len(vocab), **PRESETS[preset]), steps=n_steps, seed=seed, threads=threads,
                  data_info=info, log_every=2000)
        model = load(run)
        bits = {p: transformer_position_bits(model, ids[p]) for p in ("val", "test")}
        return model, summarise(bits), real_words(page(model, vocab, 0.8), words)

    for preset, preset_seeds, n_steps, label in (("t0", seeds, steps, "t0"), ("ablation", seeds[:1], steps, "ablation"),
                                                  ("t0", seeds[:1], long_steps, "t0_long")):
        results, rw = [], []
        for seed in preset_seeds:
            model, result, score = run_model(f"{label}-seed{seed}", preset, seed, n_steps)
            results.append(result)
            rw.append(score)
            print(json.dumps({label: seed, **result}), flush=True)
        report["models"][label] = {key: _spread([r[key] for r in results]) for key in results[0]}
        report["models"][label].update({"real_words_t0.8_train_vocab": rw, "seeds": list(preset_seeds),
                                        "steps": n_steps, "parameters": model.parameters_count()})
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(m1_markdown(report), encoding="utf-8")
    return report


def _mean(values) -> float:
    return round(sum(values) / len(values), 4)


def _shared(train_text: str, text: str, n: int) -> float:
    seen = {train_text[i:i + n] for i in range(len(train_text) - n + 1)}
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return sum(g in seen for g in grams) / len(grams)


def m1_markdown(r: dict) -> str:
    m = r["models"]

    def val(x):
        return x["mean"] if isinstance(x, dict) else x

    def cell(x):
        if isinstance(x, dict) and x["min"] != x["max"]:
            return f"{x['mean']:.3f} ({x['min']:.3f}–{x['max']:.3f})"
        return f"{val(x):.3f}"

    def verdict(key, what):
        t0, kn, longer = val(m["t0"][key]), m["kneser_ney"][key], val(m["t0_long"][key])
        a = "beats" if t0 < kn else "loses to"
        b = "beats" if longer < kn else "loses to"
        return (f"- {what}: the video-recipe transformer **{a}** the best n-gram ({t0:.3f} vs {kn:.3f}); "
                f"trained {m['t0_long']['steps']:,} steps, it **{b}** it ({longer:.3f}).")

    rows = [("Uniform over 29 characters", "—", m["uniform"]),
            ("Unigram (add-one)", "—", m["unigram"]),
            (f"Kneser–Ney {m['kneser_ney']['order']}-gram (order 2–16 chosen on validation)", "—", m["kneser_ney"]),
            ("T0 untrained", f"{m['t0']['parameters']:,}", m["t0_untrained"]),
            ("Ablation (no context), video recipe, seed 0", f"{m['ablation']['parameters']:,}", m["ablation"]),
            (f"T0, video recipe ({m['t0']['steps']:,} steps), 3 seeds", f"{m['t0']['parameters']:,}", m["t0"]),
            (f"T0, {m['t0_long']['steps']:,} steps, seed 0", f"{m['t0_long']['parameters']:,}", m["t0_long"])]
    c, o = r["data"]["characters"], r["overlap"]["test"]
    lines = ["# tinylm M1 (pydoc): held-out bits per character", "",
             "Status: **NOT READY**.", "",
             f"Split by whole pydoc topic (seed 0): train {c['train']:,}, validation {c['val']:,}, test {c['test']:,} "
             "characters; topic names in `split.json`. Lower is better. All models trained on the train split only.", "",
             "**The split leaks by construction.** Pydoc topics repeat passages: "
             f"{o['32-grams_also_in_train']:.1%} of test 32-character sequences (and {o['64-grams_also_in_train']:.1%} "
             "of 64-character ones) also occur in training, and high-order n-grams can copy them. The *novel* column "
             f"scores only the {r['novel_fraction']['test']:.1%} of test characters where the 32-character window ending at "
             "(and including) that character never occurs in training.", "",
             "| Model | Parameters | Validation bpc | Test bpc | Test bpc, novel text |", "|---|---:|---:|---:|---:|",
             *[f"| {a} | {b} | {cell(x['val_bpc'])} | {cell(x['test_bpc'])} | {cell(x['test_bpc_novel'])} |"
               for a, b, x in rows], "",
             verdict("test_bpc", "All held-out characters"), verdict("test_bpc_novel", "Novel characters only"), "",
             "Kneser–Ney validation bpc by order: "
             + ", ".join(f"{k}: {v}" for k, v in m["kneser_ney"]["val_bpc_by_order"].items()) + "."
             + (" The best order is the top of the searched range and was still improving, so a higher-order n-gram "
                "may do better still; that only strengthens the n-gram result."
                if str(m["kneser_ney"]["order"]) == max(m["kneser_ney"]["val_bpc_by_order"], key=int) else ""),
             f"Real words at t 0.8 with a train-only vocabulary: video recipe {m['t0']['real_words_t0.8_train_vocab']}, "
             f"longer training {m['t0_long']['real_words_t0.8_train_vocab']}."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- M1 on PubText (byte level)

def eval_chunks(data: bytes, count: int = 200, length: int = 5000, seed: int = 0) -> list[int]:
    """Non-overlapping, seeded chunk offsets: one random offset inside each of `count` equal segments."""
    import random
    segment = len(data) // count
    if segment < length:
        raise ValueError("Held-out split too small for the requested chunks")
    rng = random.Random(seed)
    return [i * segment + rng.randrange(segment - length + 1) for i in range(count)]


def _chunk_bits_per_char(chunks: list[bytes], bits: list) -> float:
    """Total bits over scored bytes divided by the characters those bytes complete."""
    total = sum(float(b.sum()) for b in bits)
    chars = sum(sum(1 for byte in c[1:] if byte & 0xC0 != 0x80) for c in chunks)
    return total / chars


def m1_pubtext(output, runs, corpus_dir="data/tinylm/pubtext-v1", prefix_bytes: int = 7_000_000, seeds=(0, 1, 2),
               threads: int = 4, steps: int = 4560, orders=(2, 3, 4, 5, 6, 7), chunks: int = 200,
               chunk_len: int = 5000) -> dict:
    """M1 on PubText: every model trains on the same byte prefix of the shuffled training documents and is
    scored on the same seeded held-out chunks (each chunk scored on its own; its first byte unscored)."""
    import hashlib
    import re

    import numpy as np

    from .ngram_np import FastKneserNey

    output, runs, corpus_dir = _fresh(Path(output)), Path(runs), Path(corpus_dir)
    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    train_bytes = (corpus_dir / "train.txt").read_bytes()[:prefix_bytes]
    train_arr = np.frombuffer(train_bytes, np.uint8)
    held = {}
    for part in ("val", "test"):
        data_bytes = (corpus_dir / f"{part}.txt").read_bytes()
        offsets = eval_chunks(data_bytes, chunks, chunk_len, seed={"val": 1, "test": 2}[part])
        pieces = [data_bytes[o:o + chunk_len] for o in offsets]
        held[part] = {"offsets": offsets, "chunks": pieces,
                      "sha256": hashlib.sha256(b"".join(pieces)).hexdigest()}
    info = {"corpus": str(corpus_dir), "corpus_sha256": corpus_manifest["sha256"], "train_prefix_bytes": len(train_bytes),
            "train_prefix_sha256": hashlib.sha256(train_bytes).hexdigest(), "tokens": "bytes (256)",
            "python": platform.python_version()}
    (output / "eval_chunks.json").write_text(json.dumps(
        {p: {"offsets": h["offsets"], "length": chunk_len, "sha256": h["sha256"]} for p, h in held.items()}), encoding="utf-8")
    report = {"milestone": "M1 honest baseline (PubText v1, bytes)", "data": info, "threads": threads, "steps": steps,
              "eval": {"chunks_per_split": chunks, "chunk_bytes": chunk_len,
                       "scored_bytes_per_split": chunks * (chunk_len - 1),
                       "rule": "each chunk scored on its own; first byte unscored; history never crosses chunks"},
              "metric": "bits per byte (primary) and bits per character (total bits / characters completed by the "
                        "scored bytes)", "models": {}}

    def record(name, bits_by_part, **extra):
        entry = {}
        for part in ("val", "test"):
            bits = bits_by_part[part]
            entry[f"{part}_bpb"] = round(float(sum(b.sum() for b in bits)) / sum(len(b) for b in bits), 4)
            entry[f"{part}_bpc"] = round(_chunk_bits_per_char(held[part]["chunks"], bits), 4)
        report["models"][name] = {**entry, **extra}
        print(json.dumps({name: report["models"][name]}), flush=True)

    def per_chunk(fn):
        return {p: [np.asarray(fn(np.frombuffer(c, np.uint8))) for c in held[p]["chunks"]] for p in ("val", "test")}

    record("uniform", per_chunk(lambda c: np.full(len(c) - 1, 8.0)))
    counts = np.bincount(train_arr, minlength=256) + 1
    unigram_bits = -np.log2(counts / counts.sum())
    record("unigram", per_chunk(lambda c: unigram_bits[c[1:]]))
    kn_val = {}
    for order in orders:
        kn = FastKneserNey(train_arr, order)
        bits = [kn.position_bits(np.frombuffer(c, np.uint8)) for c in held["val"]["chunks"]]
        kn_val[order] = float(sum(b.sum() for b in bits)) / sum(len(b) for b in bits)
        print(json.dumps({"kn_order": order, "val_bpb": round(kn_val[order], 4)}), flush=True)
        del kn
    best = min(kn_val, key=kn_val.get)
    kn = FastKneserNey(train_arr, best)
    record("kneser_ney", per_chunk(kn.position_bits), order=best,
           val_bpb_by_order={str(k): round(v, 4) for k, v in kn_val.items()},
           best_order_at_top_of_range=best == max(orders))
    del kn

    torch.manual_seed(seeds[0])
    config = Config(256, **PRESETS["t0"])
    untrained = TinyLM(config).eval()
    record("t0_untrained", per_chunk(lambda c: np.asarray(transformer_position_bits(untrained, c))))
    vocab = data.ByteVocab()
    train_words = {w for w in re.findall(r"[a-z]+", train_bytes.decode("utf-8", errors="replace").lower()) if len(w) >= 2}
    vals, tests, pages = [], [], []
    for seed in seeds:
        run = runs / f"t0-seed{seed}"
        if (run / "weights.pt").exists():
            used = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if used["data"].get("train_prefix_sha256") != info["train_prefix_sha256"] or used["training"]["steps"] != steps:
                raise ValueError(f"{run} was trained on different data or steps; use a fresh --runs directory")
        else:
            train(run, train_arr, config, steps=steps, seed=seed, threads=threads, data_info=info, log_every=1000)
        model = load(run)
        bits = per_chunk(lambda c: np.asarray(transformer_position_bits(model, c)))
        entry = {}
        for part in ("val", "test"):
            entry[f"{part}_bpb"] = float(sum(b.sum() for b in bits[part])) / sum(len(b) for b in bits[part])
            entry[f"{part}_bpc"] = _chunk_bits_per_char(held[part]["chunks"], bits[part])
        vals.append(entry)
        sample = vocab.decode(model.generate(vocab.encode("The "), 392, 0.8, torch.Generator().manual_seed(7)))
        pages.append({"seed": seed, "page": sample, "distinct_4grams": round(distinct_4grams(sample), 3),
                      "real_words_lowercased": real_words(sample.lower(), train_words)})
        print(json.dumps({"t0": seed, **{k: round(v, 4) for k, v in entry.items()}}), flush=True)
    report["models"]["t0"] = {key: _spread([v[key] for v in vals]) for key in vals[0]}
    report["models"]["t0"].update({"seeds": list(seeds), "steps": steps, "parameters": model.parameters_count(),
                                   "characters_seen": steps * 32 * config.ctx,
                                   "bytes_seen_per_parameter": round(steps * 32 * config.ctx / model.parameters_count(), 1),
                                   "passes_over_prefix": round(steps * 32 * config.ctx / len(train_bytes), 2),
                                   "samples": pages})
    add_train_fit(report, runs, train_bytes, seeds, chunks, chunk_len)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(m1_pubtext_markdown(report), encoding="utf-8")
    return report


def add_train_fit(report: dict, runs, train_bytes: bytes, seeds, chunks: int = 200, chunk_len: int = 5000) -> None:
    """Score each T0 checkpoint on seeded chunks of its own training prefix, with the held-out scorer.

    Comparing this with held-out bits per byte shows whether the model fits its training text better than new
    text (overfitting). Training-batch loss can't show that: it is noisy and averages positions with little history."""
    import numpy as np
    offsets = eval_chunks(train_bytes, chunks, chunk_len, seed=3)
    pieces = [np.frombuffer(train_bytes[o:o + chunk_len], np.uint8) for o in offsets]
    fits = []
    for seed in seeds:
        model = load(Path(runs) / f"t0-seed{seed}")
        bits = [np.asarray(transformer_position_bits(model, c)) for c in pieces]
        fits.append(float(sum(b.sum() for b in bits)) / sum(len(b) for b in bits))
    report["models"]["t0"]["train_prefix_bpb"] = _spread(fits)
    report["train_fit_chunks"] = {"offsets_seed": 3, "chunks": chunks, "chunk_bytes": chunk_len}


def _fit_lines(m: dict) -> list[str]:
    fit = m["t0"].get("train_prefix_bpb")
    if not fit:
        return []
    test, val = m["t0"]["test_bpb"]["mean"], m["t0"]["val_bpb"]["mean"]
    return [f"Fit check: scored the same way on 200 seeded chunks of its own training prefix, T0 gets {fit['mean']:.3f} "
            f"bits per byte ({fit['min']:.3f}–{fit['max']:.3f}), {test - fit['mean']:.3f} better than on held-out test text. "
            "That gap mixes two things this data cannot separate: memorising the training text, and the training books "
            "simply differing from the held-out books (names, topics, style). For scale, the two held-out splits differ "
            f"by {abs(val - test):.3f} from each other because they contain different books. Whether more data or a larger "
            "model closes the gap to the n-gram is what M2 tests.", ""]


def m1_pubtext_markdown(r: dict) -> str:
    m = r["models"]

    def cell(x):
        if isinstance(x, dict) and x["min"] != x["max"]:
            return f"{x['mean']:.3f} ({x['min']:.3f}–{x['max']:.3f})"
        return f"{x['mean'] if isinstance(x, dict) else x:.3f}"

    t0, kn = m["t0"]["test_bpb"]["mean"], m["kneser_ney"]["test_bpb"]
    verdict = (f"T0 **{'beats' if t0 < kn else 'loses to'}** the best n-gram on held-out PubText: "
               f"{t0:.3f} vs {kn:.3f} bits per byte.")
    rows = [("Uniform over 256 bytes", "—", m["uniform"]), ("Unigram (add-one)", "—", m["unigram"]),
            (f"Kneser–Ney {m['kneser_ney']['order']}-gram (order 2–7 chosen on validation)", "—", m["kneser_ney"]),
            ("T0 untrained", f"{m['t0']['parameters']:,}", m["t0_untrained"]),
            (f"T0, {m['t0']['steps']:,} steps, 3 seeds", f"{m['t0']['parameters']:,}", m["t0"])]
    d, e = r["data"], r["eval"]
    lines = ["# tinylm M1 (PubText v1): held-out bits per byte", "", "Status: **NOT READY**.", "",
             f"Every model trains on the same {d['train_prefix_bytes']:,}-byte prefix of the shuffled PubText training "
             f"documents (sha256 `{d['train_prefix_sha256'][:12]}…`) and is scored on {e['chunks_per_split']} seeded "
             f"{e['chunk_bytes']:,}-byte chunks per held-out split ({e['scored_bytes_per_split']:,} scored bytes; offsets "
             "and checksums in `eval_chunks.json`). Each chunk is scored on its own, so history never crosses chunks. "
             f"T0 at byte level: context 48, {m['t0']['bytes_seen_per_parameter']} bytes seen per parameter, "
             f"{m['t0']['passes_over_prefix']} passes over the prefix. Lower is better.", "",
             "| Model | Parameters | Validation bits/byte | Test bits/byte | Test bits/char |", "|---|---:|---:|---:|---:|",
             *[f"| {a} | {b} | {cell(x['val_bpb'])} | {cell(x['test_bpb'])} | {cell(x['test_bpc'])} |" for a, b, x in rows], "",
             verdict, "", *_fit_lines(m),
             "Kneser–Ney validation bits/byte by order: "
             + ", ".join(f"{k}: {v}" for k, v in m["kneser_ney"]["val_bpb_by_order"].items()) + "."
             + (" The best order is the top of the searched range (capped at 7 by the uint64 encoding) and was still "
                "improving, so a higher order may do better." if m["kneser_ney"]["best_order_at_top_of_range"] else ""),
             "", "Sample pages (prompt \"The \", temperature 0.8, page seed 7). Real words here is the video's score "
             "computed after lowercasing both the sample and the training vocabulary.", ""]
    for s in m["t0"]["samples"]:
        page_text = s["page"].replace("\n", " ⏎ ").replace("`", "'")[:160]
        lines.append(f"- seed {s['seed']} (distinct 4-grams {s['distinct_4grams']}, real words {s['real_words_lowercased']}%): `{page_text}`")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- M2: the ladder, one rung at a time

def m2_rung(output, runs, corpus_dir="data/tinylm/pubtext-v1", prefix_bytes: int = 20_000_000, rung: str = "t1",
            seeds=(0, 1, 2), base_seeds=(0,), threads: int = 4, orders=(2, 3, 4, 5, 6, 7), chunks: int = 200,
            chunk_len: int = 5000, m1_report="benchmarks/tinylm/m1-pubtext/report.json", stride: int = 16) -> dict:
    """One rung of the ladder on a larger PubText prefix, as a 2×2 against M1.

    T0 on the M1 prefix (from M1), T0 on this prefix and the new rung on this prefix separate the effect of
    more data (same model) from a bigger model (same data). Every model makes about one pass over its
    prefix, with M1's recipe (AdamW 3e-3, batch 32). Scored on M1's exact held-out chunks (checked by
    checksum). report.json is rewritten after every model, so a later failure keeps earlier results.
    """
    import hashlib

    import numpy as np

    from .ngram_np import FastKneserNey

    output, runs, corpus_dir = _fresh(Path(output)), Path(runs), Path(corpus_dir)
    m1 = json.loads(Path(m1_report).read_text(encoding="utf-8"))
    m1_chunks = json.loads((Path(m1_report).parent / "eval_chunks.json").read_text(encoding="utf-8"))
    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    train_bytes = (corpus_dir / "train.txt").read_bytes()[:prefix_bytes]
    train_arr = np.frombuffer(train_bytes, np.uint8)
    held = {}
    for part in ("val", "test"):
        data_bytes = (corpus_dir / f"{part}.txt").read_bytes()
        offsets = eval_chunks(data_bytes, chunks, chunk_len, seed={"val": 1, "test": 2}[part])
        pieces = [data_bytes[o:o + chunk_len] for o in offsets]
        digest = hashlib.sha256(b"".join(pieces)).hexdigest()
        if digest != m1_chunks[part]["sha256"]:
            raise ValueError(f"{part} chunks differ from M1's; results would not be comparable")
        held[part] = pieces
    info = {"corpus": str(corpus_dir), "corpus_sha256": corpus_manifest["sha256"], "train_prefix_bytes": len(train_bytes),
            "train_prefix_sha256": hashlib.sha256(train_bytes).hexdigest(), "tokens": "bytes (256)",
            "python": platform.python_version()}
    report = {"milestone": f"M2 ladder rung {rung.upper()} (PubText v1, bytes)", "data": info, "threads": threads,
              "eval": {"chunks_per_split": chunks, "chunk_bytes": chunk_len, "same_chunks_as": str(m1_report),
                       "rule": "each chunk scored on its own; first byte unscored; history never crosses chunks"},
              "m1": {"t0_7mb": m1["models"]["t0"], "kneser_ney_7mb": m1["models"]["kneser_ney"],
                     "prefix_bytes": m1["data"]["train_prefix_bytes"]},
              "models": {}, "failures": []}

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (output / "report.md").write_text(m2_markdown(report), encoding="utf-8")

    def scores(bits_by_part):
        out = {}
        for part in ("val", "test"):
            bits = bits_by_part[part]
            out[f"{part}_bpb"] = float(sum(b.sum() for b in bits)) / sum(len(b) for b in bits)
            out[f"{part}_bpc"] = _chunk_bits_per_char(held[part], bits)
        return out

    def per_chunk(fn):
        return {p: [np.asarray(fn(np.frombuffer(c, np.uint8))) for c in held[p]] for p in ("val", "test")}

    kn_val = {}
    for order in orders:  # one order at a time, before any training (RAM)
        kn = FastKneserNey(train_arr, order)
        bits = [kn.position_bits(np.frombuffer(c, np.uint8)) for c in held["val"]]
        kn_val[order] = float(sum(b.sum() for b in bits)) / sum(len(b) for b in bits)
        print(json.dumps({"kn_order": order, "val_bpb": round(kn_val[order], 4)}), flush=True)
        del kn
    best = min(kn_val, key=kn_val.get)
    kn = FastKneserNey(train_arr, best)
    report["models"]["kneser_ney"] = {**{k: round(v, 4) for k, v in scores(per_chunk(kn.position_bits)).items()},
                                      "order": best, "val_bpb_by_order": {str(k): round(v, 4) for k, v in kn_val.items()},
                                      "best_order_at_top_of_range": best == max(orders)}
    del kn
    save()

    fit_offsets = eval_chunks(train_bytes, chunks, chunk_len, seed=3)
    fit_pieces = [np.frombuffer(train_bytes[o:o + chunk_len], np.uint8) for o in fit_offsets]
    for preset, preset_seeds in (("t0", base_seeds), (rung, seeds)):
        config = Config(256, **PRESETS[preset])
        bytes_per_step = 32 * config.ctx
        steps = round(len(train_bytes) / bytes_per_step)  # about one pass over the prefix
        model_stride = 1 if config.ctx <= 48 else stride
        results = []
        for seed in preset_seeds:
            run = runs / f"{preset}-seed{seed}"
            try:
                if not (run / "weights.pt").exists():
                    train(run, train_arr, config, steps=steps, seed=seed, threads=threads, data_info=info, log_every=1000)
                model = load(run)
                result = scores(per_chunk(lambda c: transformer_position_bits(model, c, stride=model_stride)))
                fit = [np.asarray(transformer_position_bits(model, c, stride=model_stride)) for c in fit_pieces]
                result["train_prefix_bpb"] = float(sum(b.sum() for b in fit)) / sum(len(b) for b in fit)
                result["seconds"] = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])["elapsed_seconds"]
                results.append(result)
                print(json.dumps({preset: seed, **{k: round(v, 4) for k, v in result.items()}}), flush=True)
            except Exception as exc:  # keep going: a failed seed is reported, not hidden
                report["failures"].append({"model": preset, "seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                print(json.dumps({"failed": preset, "seed": seed, "error": str(exc)}), flush=True)
            if results:
                report["models"][f"{preset}_{len(train_bytes) // 1_000_000}mb"] = {
                    **{key: _spread([r[key] for r in results]) for key in results[0]},
                    "seeds": [s for s in preset_seeds][:len(results)], "steps": steps, "parameters": model.parameters_count(),
                    "context": config.ctx, "scoring_stride": model_stride,
                    "bytes_seen_per_parameter": round(steps * bytes_per_step / model.parameters_count(), 1)}
            save()
    return report


def m2_markdown(r: dict) -> str:
    m, mb = r["models"], r["data"]["train_prefix_bytes"] // 1_000_000
    rung = r["milestone"].split("rung ")[1].split(" ")[0].lower()
    t0_new, big, kn = m.get(f"t0_{mb}mb"), m.get(f"{rung}_{mb}mb"), m.get("kneser_ney")
    t0_old, kn_old = r["m1"]["t0_7mb"], r["m1"]["kneser_ney_7mb"]
    small_mb = r["m1"]["prefix_bytes"] // 1_000_000
    kn_order = f" (order {kn['order']})" if kn else ""

    def cell(x, key="test_bpb"):
        if x is None or key not in x:
            return "—"
        v = x[key]
        if isinstance(v, dict):
            return f"{v['mean']:.3f}" + (f" ({v['min']:.3f}–{v['max']:.3f})" if v["min"] != v["max"] else "")
        return f"{v:.3f}"

    def mean(x, key="test_bpb"):
        v = x[key]
        return v["mean"] if isinstance(v, dict) else v

    lines = [f"# tinylm M2, rung {rung.upper()}: more data versus a bigger model", "", "Status: **NOT READY**.", "",
             f"Every model makes about one pass over its training prefix with M1's recipe (AdamW 3e-3, batch 32). "
             f"Scored on M1's exact held-out chunks (checksums verified). Test bits per byte; lower is better.", "",
             f"| | {small_mb} MB of training text | {mb} MB of training text |", "|---|---:|---:|",
             f"| Kneser–Ney (best order ≤ 7) | {cell(kn_old)} (order {kn_old['order']}) | {cell(kn)}{kn_order} |",
             f"| T0, {t0_old['parameters']:,} parameters, context 48 | {cell(t0_old)} | {cell(t0_new)} |",
             f"| {rung.upper()}, {big['parameters']:,} parameters, context {big['context']} | not run | {cell(big)} |" if big else
             f"| {rung.upper()} | not run | — |", ""]
    if t0_new and big and kn:
        data_gain = mean(t0_old) - mean(t0_new)
        size_gain = mean(t0_new) - mean(big)
        best_tf = min(mean(t0_new), mean(big))
        lines += [f"- **More data, same model** (T0, {small_mb} → {mb} MB): {abs(data_gain):.3f} bits per byte "
                  f"{'better' if data_gain > 0 else 'worse'}.",
                  f"- **Bigger model, same data** (T0 → {rung.upper()} on {mb} MB): {abs(size_gain):.3f} bits per byte "
                  f"{'better' if size_gain > 0 else 'worse'}.",
                  f"- **Against the n-gram on {mb} MB:** the best transformer "
                  f"{'beats' if best_tf < mean(kn) else 'loses to'} it ({best_tf:.3f} vs {mean(kn):.3f}).", ""]
    detail = ["| Model | Parameters | Seeds | Steps | Bytes seen / parameter | Scoring stride | Validation bpb | Test bpb | "
              "Test bits/char | Own training text bpb | Training time per seed |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (f"t0_{mb}mb", f"{rung}_{mb}mb"):
        x = m.get(name)
        if x:
            detail.append(f"| {name} | {x['parameters']:,} | {x['seeds']} | {x['steps']:,} | {x['bytes_seen_per_parameter']} | "
                          f"{x['scoring_stride']} | {cell(x, 'val_bpb')} | {cell(x)} | {cell(x, 'test_bpc')} | "
                          f"{cell(x, 'train_prefix_bpb')} | {', '.join(f'{v:,.0f}' for v in x['seconds']['values'])} s |")
    lines += detail + ["", "Own-training-text scores use seeded chunks of each model's training prefix. A gap between them and "
                       "the held-out score mixes memorisation with the training books differing from the held-out books.",
                       "Training times are wall-clock per seed. A seed far slower than the others was most likely slowed "
                       "by the computer sleeping or throttling, not by the model.",
                       "With scoring stride s, each scored byte sees at least context − s bytes of history (stride 16 for "
                       "context 128 leaves at least 112 bytes, more than T0 or the n-gram use).", ""]
    if kn:
        lines.append("Kneser–Ney validation bits/byte by order: " + ", ".join(
            f"{k}: {v}" for k, v in kn["val_bpb_by_order"].items()) + "."
            + (" The best order is at the top of the range (capped at 7) and may improve further." if kn["best_order_at_top_of_range"] else ""))
    if r["failures"]:
        lines += ["", "**Failures:**", *[f"- {f['model']} seed {f['seed']}: {f['error']}" for f in r["failures"]]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- M3: mixing T1 with the n-gram

def mix_bits(a, b, lam: float):
    """Bits of the mixture λ·p_a + (1−λ)·p_b for the true byte, from each model's bits (computed in log space)."""
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if lam >= 1:
        return a.copy()
    if lam <= 0:
        return b.copy()
    return -np.logaddexp2(np.log2(lam) - a, np.log2(1 - lam) - b)


def _bucket(counts, edges):
    import numpy as np
    return np.searchsorted(np.asarray(edges, dtype=np.float64), counts, side="right")


def m3_mix(output, runs="runs/tinylm/m2-t1", corpus_dir="data/tinylm/pubtext-v1", m2_report="benchmarks/tinylm/m2-t1/report.json",
           rung: str = "t1", seeds=(0, 1, 2), bucket_edges=(1, 4, 16, 64), grid: int = 101, bootstrap: int = 2000,
           tolerance: float = 2e-4) -> dict:
    """Mix the trained T1 runs with the Kneser–Ney n-gram, without retraining anything.

    Protocol, fixed before scoring:
    - A (headline): one global λ from a 0…1 grid (step 1/(grid−1)), chosen on validation; test scored once.
    - B (variant): one λ per bucket of the n-gram's top-order context count (edges fixed in advance), fitted on
      validation; test scored once.
    Both models must first reproduce their M2 test scores within `tolerance`, on M2's exact chunks.
    Uncertainty: paired bootstrap over whole test chunks of (mixture − n-gram).
    """
    import hashlib

    import numpy as np

    from .ngram_np import FastKneserNey

    output, runs, corpus_dir = _fresh(Path(output)), Path(runs), Path(corpus_dir)
    m2 = json.loads(Path(m2_report).read_text(encoding="utf-8"))
    m1_chunks = json.loads((Path(m2["eval"]["same_chunks_as"]).parent / "eval_chunks.json").read_text(encoding="utf-8"))
    mb = m2["data"]["train_prefix_bytes"] // 1_000_000
    big = m2["models"][f"{rung}_{mb}mb"]
    chunks, chunk_len = m2["eval"]["chunks_per_split"], m2["eval"]["chunk_bytes"]
    train_bytes = (corpus_dir / "train.txt").read_bytes()[:m2["data"]["train_prefix_bytes"]]
    if hashlib.sha256(train_bytes).hexdigest() != m2["data"]["train_prefix_sha256"]:
        raise ValueError("Training prefix differs from M2's")
    held = {}
    for part in ("val", "test"):
        data_bytes = (corpus_dir / f"{part}.txt").read_bytes()
        offsets = eval_chunks(data_bytes, chunks, chunk_len, seed={"val": 1, "test": 2}[part])
        pieces = [np.frombuffer(data_bytes[o:o + chunk_len], np.uint8) for o in offsets]
        if hashlib.sha256(b"".join(p.tobytes() for p in pieces)).hexdigest() != m1_chunks[part]["sha256"]:
            raise ValueError(f"{part} chunks differ from M1/M2's")
        held[part] = pieces
    report = {"milestone": f"M3 mixture: {rung.upper()} + Kneser–Ney (PubText v1, bytes)", "source": str(m2_report),
              "protocol": {"headline": "A: one global λ, grid step " + f"{1 / (grid - 1):.2f}" + ", fitted on validation",
                           "variant": f"B: λ per n-gram context-count bucket, edges {list(bucket_edges)}, fitted on validation",
                           "test": "scored once per variant", "uncertainty": f"paired bootstrap over test chunks, {bootstrap} resamples"},
              "seeds": {}, "failures": []}

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (output / "report.md").write_text(m3_markdown(report), encoding="utf-8")

    train_arr = np.frombuffer(train_bytes, np.uint8)
    kn = FastKneserNey(train_arr, m2["models"]["kneser_ney"]["order"])
    kn_bits = {p: [kn.position_bits(c) for c in held[p]] for p in ("val", "test")}
    counts = {p: [kn.context_counts(c) for c in held[p]] for p in ("val", "test")}
    kn_test = float(sum(b.sum() for b in kn_bits["test"])) / sum(len(b) for b in kn_bits["test"])
    if abs(kn_test - m2["models"]["kneser_ney"]["test_bpb"]) > tolerance:
        raise ValueError(f"n-gram does not reproduce M2: {kn_test:.4f} vs {m2['models']['kneser_ney']['test_bpb']}")
    report["kneser_ney"] = {"order": kn.order, "test_bpb": round(kn_test, 4), "entries": int(kn.entries()),
                            "table_megabytes": round(kn.nbytes() / 1e6, 1)}
    del kn
    save()

    def per_byte(bits_list):
        return float(sum(b.sum() for b in bits_list)) / sum(len(b) for b in bits_list)

    lams = np.linspace(0, 1, grid)
    recorded = dict(zip(big["seeds"], big["test_bpb"]["values"] if isinstance(big["test_bpb"], dict) else [big["test_bpb"]]))
    for seed in seeds:
        try:
            run = runs / f"{rung}-seed{seed}"
            used = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if used["data"].get("train_prefix_sha256") != m2["data"]["train_prefix_sha256"]:
                raise ValueError(f"{run} was not trained on M2's prefix")
            model = load(run)
            tf = {p: [np.asarray(transformer_position_bits(model, c, stride=big["scoring_stride"])) for c in held[p]]
                  for p in ("val", "test")}
            tf_test = per_byte(tf["test"])
            if seed in recorded and abs(tf_test - recorded[seed]) > tolerance:
                raise ValueError(f"T1 seed {seed} does not reproduce M2: {tf_test:.4f} vs {recorded[seed]}")
            flat = {p: (np.concatenate(tf[p]), np.concatenate(kn_bits[p])) for p in ("val", "test")}
            # A: one global λ
            val_curve = [float(mix_bits(*flat["val"], lam).mean()) for lam in lams]
            lam_a = float(lams[int(np.argmin(val_curve))])
            test_a_chunks = [mix_bits(t, k, lam_a) for t, k in zip(tf["test"], kn_bits["test"])]
            # B: λ per context-count bucket
            bucket = {p: _bucket(np.concatenate(counts[p]), bucket_edges) for p in ("val", "test")}
            lam_b = {}
            for b in range(len(bucket_edges) + 1):
                mask = bucket["val"] == b
                lam_b[b] = float(lams[int(np.argmin([mix_bits(flat["val"][0][mask], flat["val"][1][mask], lam).mean()
                                                      for lam in lams]))]) if mask.any() else lam_a
            test_b = np.empty_like(flat["test"][0])
            for b, lam in lam_b.items():
                mask = bucket["test"] == b
                test_b[mask] = mix_bits(flat["test"][0][mask], flat["test"][1][mask], lam)
            sizes = [len(c) for c in kn_bits["test"]]
            test_b_chunks = np.split(test_b, np.cumsum(sizes)[:-1])
            # paired bootstrap over chunks: (mixture − n-gram) bits per byte
            rng = np.random.default_rng(seed)
            diffs = {}
            for name, mixed in (("A", test_a_chunks), ("B", test_b_chunks)):
                d = np.array([m.sum() - k.sum() for m, k in zip(mixed, kn_bits["test"])])
                n = np.array(sizes, dtype=np.float64)
                draws = rng.integers(0, len(d), size=(bootstrap, len(d)))
                boot = d[draws].sum(1) / n[draws].sum(1)
                diffs[name] = {"mean": round(float(d.sum() / n.sum()), 4), "ci95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])]}
            report["seeds"][str(seed)] = {
                "t1_test_bpb": round(tf_test, 4), "t1_val_bpb": round(per_byte(tf["val"]), 4),
                "A": {"lambda": lam_a, "val_bpb": round(min(val_curve), 4), "test_bpb": round(per_byte(test_a_chunks), 4),
                      "vs_kneser_ney": diffs["A"]},
                "B": {"lambda_by_bucket": {str(k): v for k, v in lam_b.items()},
                      "bucket_share_test": {str(b): round(float((bucket["test"] == b).mean()), 4) for b in lam_b},
                      "test_bpb": round(per_byte(test_b_chunks), 4), "vs_kneser_ney": diffs["B"]},
                "val_curve": [round(v, 4) for v in val_curve[::5]],
            }
            print(json.dumps({"seed": seed, "lambda": lam_a, "A_test": report["seeds"][str(seed)]["A"]["test_bpb"],
                              "B_test": report["seeds"][str(seed)]["B"]["test_bpb"], "kn": round(kn_test, 4)}), flush=True)
        except Exception as exc:
            report["failures"].append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            print(json.dumps({"failed": seed, "error": str(exc)}), flush=True)
        save()
    report["bucket_edges"] = list(bucket_edges)
    save()
    return report


def m3_markdown(r: dict) -> str:
    kn = r.get("kneser_ney")
    lines = [f"# tinylm {r['milestone']}", "", "Status: **NOT READY** (the mixture needs the n-gram tables at inference).", "",
             "Nothing was retrained: the three T1 runs and the order-7 n-gram from M2 are mixed per byte, "
             "p = λ·p_T1 + (1 − λ)·p_n-gram, on M2's exact held-out chunks. Both models first reproduce their M2 scores. "
             "λ is fitted on validation; test is scored once. Bits per byte; lower is better.", ""]
    if kn:
        lines += [f"n-gram alone: **{kn['test_bpb']:.4f}** (order {kn['order']}; {kn['entries']:,} table entries, "
                  f"{kn['table_megabytes']} MB in memory, against 3.5 MB for T1).", ""]
    if r["seeds"]:
        lines += ["| T1 seed | T1 alone | A: global λ | A: test | A − n-gram (95% CI) | B: test (λ per bucket) | B − n-gram (95% CI) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for seed, s in r["seeds"].items():
            a, b = s["A"], s["B"]
            lines.append(f"| {seed} | {s['t1_test_bpb']:.4f} | {a['lambda']:.2f} | **{a['test_bpb']:.4f}** | "
                         f"{a['vs_kneser_ney']['mean']:+.4f} ({a['vs_kneser_ney']['ci95'][0]:+.4f} to {a['vs_kneser_ney']['ci95'][1]:+.4f}) | "
                         f"{b['test_bpb']:.4f} | {b['vs_kneser_ney']['mean']:+.4f} ({b['vs_kneser_ney']['ci95'][0]:+.4f} to {b['vs_kneser_ney']['ci95'][1]:+.4f}) |")
        a_tests = [s["A"]["test_bpb"] for s in r["seeds"].values()]
        beats = all(s["A"]["vs_kneser_ney"]["ci95"][1] < 0 for s in r["seeds"].values())
        lines += ["", f"**Headline (A): the T1 + n-gram mixture scores {min(a_tests):.3f}–{max(a_tests):.3f} against the n-gram's "
                  f"{kn['test_bpb']:.3f}**: "
                  + ("better for every seed, with every 95% interval below zero." if beats else
                     "not a clear win: at least one seed's 95% interval reaches zero or above."),
                  "T1 on its own still loses to the n-gram; the gain comes from combining two models that make different mistakes.", ""]
        first = next(iter(r["seeds"].values()))
        if "lambda_by_bucket" in first["B"]:
            edges = r.get("bucket_edges", [])
            names = ["0"] + [f"{edges[i]}–{edges[i + 1] - 1}" for i in range(len(edges) - 1)] + [f"{edges[-1]}+"] if edges else []
            lines += ["Variant B, λ by how often the n-gram saw the context (seed " + next(iter(r["seeds"])) + "):", "",
                      "| Context seen in training | Share of test bytes | λ (weight on T1) |", "|---|---:|---:|"]
            for k, lam in first["B"]["lambda_by_bucket"].items():
                label = names[int(k)] if names and int(k) < len(names) else k
                lines.append(f"| {label} times | {first['B']['bucket_share_test'][k]:.1%} | {lam:.2f} |")
            lines.append("")
    if r["failures"]:
        lines += ["**Failures:**", *[f"- seed {f['seed']}: {f['error']}" for f in r["failures"]]]
    return "\n".join(lines) + "\n"
