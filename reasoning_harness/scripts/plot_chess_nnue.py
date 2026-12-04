"""Draw depth 5 charts from saved results; no hard-coded scores.

Inputs (evidence/chess_nnue/): chessbench_leaderboard_2026-11-01.json (ChessBench LLM's
published leaderboard), kagi_llm_chess_puzzles_2025-04-26.csv (Kagi's published table),
games_chessbench.json, puzzles_nnue_full.json and games_ablation_*.json (our runs), and
games_ts_chessbench*.jsonl / .json (the arena's TypeScript port, bench.py --a depth5).
usage: python scripts/plot_chess_nnue.py   -> evidence/chess_nnue/*.png
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence" / "chess_nnue"
US, ANCHOR, OTHER = "#e4572e", "#7a869a", "#b9c2cf"
FAMILIES = ["gemini", "gpt", "claude", "grok", "deepseek", "o3"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e9ef", zorder=0)


def barh(rows, title, subtitle, xlabel, path, fmt="{:.0f}"):
    """rows: (label, value, colour, err_lo, err_hi) best first."""
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.2))
    y = range(len(rows))
    vals = [r[1] for r in rows]
    err = [[r[1] - r[3] for r in rows], [r[4] - r[1] for r in rows]] if rows[0][3] is not None else None
    ax.barh(y, vals, color=[r[2] for r in rows], xerr=err, ecolor="#555", capsize=3, zorder=3)
    ax.set_yticks(list(y), [r[0] for r in rows])
    right = [r[4] if r[4] is not None else r[1] for r in rows]
    for i, v in enumerate(vals):  # label sits past the interval, never on it
        ax.text(right[i] + max(right) * 0.015, i, fmt.format(v), va="center", fontsize=9)
    ax.set_xlim(0, max(right) * 1.14)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=9, color="#555")
    ax.set_xlabel(xlabel)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def chessbench():
    board = json.loads((EV / "chessbench_leaderboard_2026-11-01.json").read_text())
    ours = json.loads((EV / "games_chessbench.json").read_text())["chessbench_rating"]
    best = {}
    for r in board:
        if r.get("is_anchor") or r["games_played"] < 10:
            continue
        fam = next((f for f in FAMILIES if r["player_id"].startswith(f)), None)
        if fam and (fam not in best or r["rating"] > best[fam]["rating"]):
            best[fam] = r
    rows = [("depth 5 (ours, 4.8 MB)", ours["rating"], US, ours["lo"], ours["hi"])]
    played = {"random-bot", "maia-1100", "maia-1900"}  # anchors we actually played; eubos was not
    rows += [(f"{r['player_id']} (anchor)", r["rating"], ANCHOR, r["rating"], r["rating"])
             for r in board if r.get("is_anchor") and r["player_id"] in played]
    rows += [(r["player_id"], r["rating"], OTHER, r["confidence_low"], r["confidence_high"]) for r in best.values()]
    rows.sort(key=lambda r: -r[1])
    barh(rows, "Rating on the ChessBench LLM scale",
         "Lichess Classical scale; best LLM per family with 10+ games (leaderboard of 2026-11-01)",
         "rating (95% interval)", EV / "chessbench.png")


def kagi():
    ours = json.loads((EV / "puzzles_nnue_full.json").read_text())["kagi"]
    rows = [("depth 5 (ours)", 100 * ours["rate"], US, None, None)]
    rows += [(r["model"], float(r["solved_pct"]), OTHER, None, None)
             for r in csv.DictReader(open(EV / "kagi_llm_chess_puzzles_2025-04-26.csv"))]
    rows.sort(key=lambda r: -r[1])
    barh(rows, "Kagi llm-chess-puzzles", "First move correct on the same 1,000 Lichess puzzles (Kagi table of 2025-04-26)",
         "% solved", EV / "kagi_puzzles.png", "{:.1f}%")


def ablation():
    rows = []
    for tag, label in [("nnue_full", "depth 5: NN eval + new search"), ("nnue_plain", "NN eval + old search"),
                       ("pst_full", "old eval + new search"), ("pst_plain", "old eval + old search")]:
        p = EV / f"games_ablation_{tag}.json"
        if p.exists():
            s = json.loads(p.read_text())["opponents"]["engine4"]
            rows.append((f"{label} ({s['games']} games)", s["score"] * 100, US if tag == "nnue_full" else OTHER, None, None))
    barh(rows, "Ablation: score vs LLM Chess Arena engine-4", "Both sides 3 s/move; 50% = equal strength",
         "% of points scored", EV / "ablation.png", "{:.0f}%")


def port():
    """Python engine vs the arena's TypeScript port, same weights, same ChessBench games (60+0.6)."""
    runs = [("Python (chess_nnue)", "chessbench", OTHER), ("TypeScript (arena local/neural)", "ts_chessbench", US)]
    if not (EV / "games_ts_chessbench.json").exists():
        return
    rating = []
    nps = []
    for label, tag, colour in runs:
        r = json.loads((EV / f"games_{tag}.json").read_text())["chessbench_rating"]
        rating.append((label, r["rating"], colour, r["lo"], r["hi"]))
        games = [json.loads(l) for f in EV.glob(f"games_{tag}_vs_*.jsonl") for l in f.read_text().splitlines()]
        nodes = sum(sum(g["a_nodes"]) for g in games)
        secs = sum(sum(g["a_ms"]) for g in games) / 1000
        nps.append((label, nodes / secs, colour, None, None))
    barh(sorted(rating, key=lambda r: -r[1]), "ChessBench rating: Python engine vs TypeScript port",
         "300 games each vs maia1100, maia1900, random at 60+0.6; 95% likelihood interval",
         "rating (ChessBench LLM scale)", EV / "port_chessbench.png")
    barh(sorted(nps, key=lambda r: -r[1]), "Search speed: Python engine vs TypeScript port",
         "Same ChessBench games; total nodes / total thinking time, one thread per game",
         "nodes per second", EV / "port_nps.png")


if __name__ == "__main__":
    port()
    chessbench()
    kagi()
    ablation()
