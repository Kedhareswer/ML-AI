import argparse
import json

from . import data, milestones
from .model import PRESETS, Config
from .train import load, train


def main(argv=None):
    parser = argparse.ArgumentParser(description="Small character language models trained from scratch")
    parser.add_argument("--threads", type=int, default=4)
    subs = parser.add_subparsers(dest="command", required=True)
    tr = subs.add_parser("train", help="Train on the video's pydoc corpus (whole corpus or the train split)")
    tr.add_argument("--run", required=True)
    tr.add_argument("--preset", choices=sorted(PRESETS), default="t0")
    tr.add_argument("--split", choices=["all", "train"], default="all")
    tr.add_argument("--steps", type=int, default=2001)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--resume", action="store_true")
    sample = subs.add_parser("sample", help="Generate text from a trained run")
    sample.add_argument("--run", required=True)
    sample.add_argument("--prompt", default="the ")
    sample.add_argument("--chars", type=int, default=200)
    sample.add_argument("--temperature", type=float, default=0.8)
    sample.add_argument("--seed", type=int, default=7)
    for name in ("m0", "m1-pydoc"):
        m = subs.add_parser(name, help=f"Run milestone {name.upper()} and write its evidence")
        m.add_argument("--output", required=True, help="Fresh evidence directory, e.g. benchmarks/tinylm/m0")
        m.add_argument("--runs", required=True, help="Directory for run weights, e.g. runs/tinylm/m0")
        m.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        m.add_argument("--steps", type=int, default=2001)
        m.add_argument("--long-steps", type=int, default=20010, help="M1 only: steps for the longer-trained T0")
    pub = subs.add_parser("m1-pubtext", help="Run milestone M1 on the PubText corpus (byte level)")
    pub.add_argument("--output", required=True, help="Fresh evidence directory, e.g. benchmarks/tinylm/m1-pubtext")
    pub.add_argument("--runs", required=True, help="Directory for run weights, e.g. runs/tinylm/m1-pubtext")
    pub.add_argument("--corpus", default="data/tinylm/pubtext-v1")
    pub.add_argument("--prefix-bytes", type=int, default=7_000_000)
    pub.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    pub.add_argument("--steps", type=int, default=4560)
    m2 = subs.add_parser("m2", help="Run one rung of the M2 ladder on PubText (a 2x2 against M1)")
    m2.add_argument("--output", required=True, help="Fresh evidence directory, e.g. benchmarks/tinylm/m2-t1")
    m2.add_argument("--runs", required=True, help="Directory for run weights, e.g. runs/tinylm/m2-t1")
    m2.add_argument("--rung", default="t1", choices=["t1"])
    m2.add_argument("--corpus", default="data/tinylm/pubtext-v1")
    m2.add_argument("--prefix-bytes", type=int, default=20_000_000)
    m2.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    m2.add_argument("--base-seeds", type=int, nargs="+", default=[0], help="Seeds for T0 on the same prefix")
    m3 = subs.add_parser("m3-mix", help="Mix trained T1 runs with the n-gram (no retraining)")
    m3.add_argument("--output", required=True, help="Fresh evidence directory, e.g. benchmarks/tinylm/m3-mix")
    m3.add_argument("--runs", default="runs/tinylm/m2-t1")
    m3.add_argument("--m2-report", default="benchmarks/tinylm/m2-t1/report.json")
    m3.add_argument("--corpus", default="data/tinylm/pubtext-v1")
    m3.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args(argv)

    if args.command == "train":
        text = data.video_corpus() if args.split == "all" else data.pydoc_split()[0]["train"]
        vocab = data.Vocab("".join(sorted(data.KEEP)))
        result = train(args.run, vocab.encode(text), Config(len(vocab), **PRESETS[args.preset]), steps=args.steps,
                       seed=args.seed, threads=args.threads, resume=args.resume,
                       data_info={"corpus": f"pydoc video cleaning, split={args.split}", "characters": len(text)})
        print(json.dumps(result))
    elif args.command == "sample":
        import torch
        model = load(args.run)
        vocab = data.Vocab("".join(sorted(data.KEEP)))
        ids = model.generate(vocab.encode(args.prompt), args.chars, args.temperature, torch.Generator().manual_seed(args.seed))
        print(vocab.decode(ids))
    elif args.command == "m1-pubtext":
        milestones.m1_pubtext(args.output, args.runs, args.corpus, args.prefix_bytes, tuple(args.seeds), args.threads, args.steps)
    elif args.command == "m2":
        milestones.m2_rung(args.output, args.runs, args.corpus, args.prefix_bytes, args.rung, tuple(args.seeds),
                           tuple(args.base_seeds), args.threads)
    elif args.command == "m3-mix":
        milestones.m3_mix(args.output, args.runs, args.corpus, args.m2_report, seeds=tuple(args.seeds))
    elif args.command == "m0":
        milestones.m0(args.output, args.runs, tuple(args.seeds), args.threads, args.steps)
    else:
        milestones.m1_pydoc(args.output, args.runs, tuple(args.seeds), args.threads, args.steps, long_steps=args.long_steps)


if __name__ == "__main__":
    main()
