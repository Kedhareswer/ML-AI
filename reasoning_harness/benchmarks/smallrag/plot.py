"""Render the evaluation figures from report.json."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    directory = ap.parse_args().folder
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    runs = [report[f"evaluation_top{k}"] for k in (1, 4)]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    metrics = ["gold_span_retrieval_pct", "token_f1_pct", "exact_match_pct", "unanswerable_correct_pct"]
    pos = np.arange(len(metrics))
    for run, shift, k, color in zip(runs, [-0.18, 0.18], [1, 4], ["#506782", "#007868"]):
        bars = ax.bar(pos + shift, [run[m] for m in metrics], width=0.34, color=color, label=f"Top {k}")
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set(xticks=pos, xticklabels=["Gold span retrieved", "Token F1", "Exact match", "Correct abstentions"],
           ylabel="Percent", ylim=(0, 108), title="SmallRAG on 160 SQuAD 2.0 questions")
    ax.legend(loc="lower right")
    fig.savefig(directory / "quality.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4), layout="constrained")
    limit = max(max(row) for run in runs for row in run["matrix"])
    for ax, run, k in zip(axes, runs, [1, 4]):
        matrix = np.array(run["matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=limit)
        for (i,j), value in np.ndenumerate(matrix):
            ax.text(j,i,str(value),ha="center",va="center",fontsize=18,color="white" if value > limit/2 else "#172230")
        ax.set(xticks=[0,1],xticklabels=["Abstain","Answer"], yticks=[0,1],
               yticklabels=["Unanswerable","Answerable"],xlabel="System decision",
               title=f"Top {k} · margin {run['margin']}")
    axes[0].set_ylabel("Dataset label")
    fig.suptitle("Answerability decisions · 80 questions per row")
    fig.savefig(directory / "confusion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
