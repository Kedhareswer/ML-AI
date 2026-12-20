"""Benchmarks against outside players, on scales other people already use.

Opponents (--b):
  maia1100, maia1900, random  ChessBench LLM anchors (Lichess Classical scale:
                              1628, 1816, 400). Maia runs in lc0 at nodes=1,
                              as ChessBench does, so our rating sits on the same
                              scale as the LLMs on its leaderboard.
  sf<elo>                     Stockfish with UCI_LimitStrength (CCRL 40/4 scale,
                              calibrated at 60s+0.6s).
  engine4                     LLM Chess Arena's local/engine-4, run unchanged
                              from that repo (depth 4, 3000 ms).
  depth5                      the arena's TypeScript port of nnue:full
                              (local/neural), run in Node; usable as --a.
  nnue:full, pst:plain, ...   our own engine configurations (ablation).

    python -m chess_nnue.bench openings --stockfish SF.exe
    python -m chess_nnue.bench games --a nnue:full --b maia1100 maia1900 --games 100 --ms 1000 ...
    python -m chess_nnue.bench puzzles --a nnue:full --ms 1000 --kagi puzzles.csv

Every opening (4-8 random plies, kept if Stockfish scores it within 100 cp)
is played twice with colours swapped. Games are drawn at 200 plies.
"""
import argparse
import json
import math
import multiprocessing as mp
import random
import subprocess
import time
from pathlib import Path

import chess
import chess.engine

from .engine import Engine, PST_Eval
from .net import NNUE

HERE = Path(__file__).parent
OPENINGS = HERE / "openings.txt"
MAX_PLIES = 200
# ChessBench LLM fixed anchor ratings (config/benchmark.yaml, leaderboard of 2026-11-01)
CHESSBENCH = {"maia1100": 1628, "maia1900": 1816, "random": 400}


def make_engine(spec, weights):
    ev, search = spec.split(":")
    return Engine(NNUE(weights) if ev == "nnue" else PST_Eval(), search)


def think_ms(clock_ms, inc_ms):
    return max(20, min(clock_ms / 20 + inc_ms * 0.75, clock_ms / 2 - 50))


class Ours:
    def __init__(self, spec, weights):
        self.e = make_engine(spec, weights)

    def move(self, board, ms, clocks):
        move, info = self.e.search(board, ms or think_ms(clocks[board.turn], clocks["inc"]))
        return move, info

    def close(self):
        pass


class UCI:
    def __init__(self, spec, tools):
        if spec.startswith("sf"):
            self.e = chess.engine.SimpleEngine.popen_uci(tools["stockfish"])
            self.e.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": int(spec[2:])})
            self.limit = None
        else:
            weights = Path(tools["maia_dir"]) / f"maia-{spec[4:]}.pb.gz"
            self.e = chess.engine.SimpleEngine.popen_uci([tools["lc0"], f"--weights={weights}"])
            self.e.configure({"Threads": 1})
            self.limit = chess.engine.Limit(nodes=1)

    def move(self, board, ms, clocks):
        limit = self.limit or (chess.engine.Limit(time=ms / 1000) if ms else chess.engine.Limit(
            white_clock=clocks[chess.WHITE] / 1000, black_clock=clocks[chess.BLACK] / 1000,
            white_inc=clocks["inc"] / 1000, black_inc=clocks["inc"] / 1000))
        return self.e.play(board, limit).move, None

    def close(self):
        self.e.quit()


class Engine4:
    def __init__(self, tools):
        arena = tools["arena"]
        tsx = Path(arena) / "node_modules" / "tsx" / "dist" / "cli.mjs"
        self.p = subprocess.Popen(["node", str(tsx), str(HERE / "baselines" / "engine4.mts"), arena],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def move(self, board, ms, clocks):
        seen = set()
        walk = chess.Board()
        seen.add(walk.epd())
        for m in board.move_stack:
            walk.push(m)
            seen.add(walk.epd())
        repeat = []
        for m in board.legal_moves:
            san = board.san(m)
            board.push(m)
            if board.epd() in seen:
                repeat.append(san)
            board.pop()
        self.p.stdin.write(json.dumps({"fen": board.fen(), "repeat": repeat}) + "\n")
        return chess.Move.from_uci(self.p.stdout.readline().strip()), None

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class Depth5TS:
    def __init__(self, tools):
        arena = tools["arena"]
        tsx = Path(arena) / "node_modules" / "tsx" / "dist" / "cli.mjs"
        self.p = subprocess.Popen(["node", str(tsx), str(HERE / "baselines" / "depth5.mts"), arena],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def move(self, board, ms, clocks):
        walk, history = chess.Board(), []
        for m in board.move_stack:
            history.append(walk.fen())
            walk.push(m)
        ms = ms or think_ms(clocks[board.turn], clocks["inc"])
        self.p.stdin.write(json.dumps({"fen": board.fen(), "history": history, "ms": ms}) + "\n")
        info = json.loads(self.p.stdout.readline())
        return chess.Move.from_uci(info.pop("uci")), info

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class RandomMover:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def move(self, board, ms, clocks):
        return self.rng.choice(list(board.legal_moves)), None

    def close(self):
        pass


def make_player(spec, job):
    if ":" in spec:
        return Ours(spec, job["weights"])
    if spec.startswith("sf") or spec.startswith("maia"):
        return UCI(spec, job["tools"])
    if spec == "engine4":
        return Engine4(job["tools"])
    if spec == "depth5":
        return Depth5TS(job["tools"])
    if spec == "random":
        return RandomMover(job["oi"] * 2 + job["color"])
    raise ValueError(spec)


def play(job):
    """One game between job["a"] (ours, scored) and job["b"]."""
    a, b = make_player(job["a"], job), make_player(job["b"], job)
    board = chess.Board()
    for u in job["opening"]:
        board.push_uci(u)
    clocks = {chess.WHITE: job["base_ms"], chess.BLACK: job["base_ms"], "inc": job["inc_ms"]}
    stats = {"a_ms": [], "a_nodes": [], "a_depth": [], "b_ms": [], "b_nodes": []}
    try:
        while True:
            out = board.outcome(claim_draw=True)
            if out:
                result, term = out.result(), out.termination.name.lower()
                break
            if board.ply() >= MAX_PLIES:
                result, term = "1/2-1/2", "adjudicated_200"
                break
            us = board.turn == job["color"]
            side = "a" if us else "b"
            t0 = time.perf_counter()
            move, info = (a if us else b).move(board, job["move_ms"], clocks)
            ms = (time.perf_counter() - t0) * 1000
            stats[side + "_ms"].append(ms)
            if info:
                stats[side + "_nodes"].append(info["nodes"])
                if us:
                    stats["a_depth"].append(info["depth"])
            if not job["move_ms"]:
                clocks[board.turn] += job["inc_ms"] - ms
                if clocks[board.turn] <= 0:
                    result, term = ("0-1" if board.turn == chess.WHITE else "1-0"), "time"
                    break
            board.push(move)
    finally:
        a.close()
        b.close()
    score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
    if job["color"] == chess.BLACK:
        score = 1 - score
    return {"opening": job["oi"], "color": "white" if job["color"] else "black", "a": job["a"], "b": job["b"],
            "result": result, "score": score, "termination": term, "plies": board.ply(),
            "moves": " ".join(m.uci() for m in board.move_stack), **stats}


def elo(score):
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def summarize(games):
    w = sum(g["score"] == 1 for g in games)
    l = sum(g["score"] == 0 for g in games)
    n = len(games)
    d = n - w - l
    s = (w + d / 2) / n
    # normal approximation on per-game scores, mapped to Elo
    var = (w * (1 - s) ** 2 + l * s ** 2 + d * (0.5 - s) ** 2) / n
    se = math.sqrt(var / n)
    flat = lambda k: [x for g in games for x in g.get(k, [])]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    rnd = lambda x: round(x) if x is not None else None
    nps = lambda side: rnd(sum(flat(side + "_nodes")) / (sum(flat(side + "_ms")) / 1000)) if flat(side + "_nodes") else None
    return {"games": n, "w": w, "l": l, "d": d, "score": round(s, 4), "elo_diff": round(elo(s)),
            "elo_lo": round(elo(s - 1.96 * se)), "elo_hi": round(elo(s + 1.96 * se)),
            "a_ms_per_move": rnd(mean(flat("a_ms"))), "a_nps": nps("a"), "a_depth": round(mean(flat("a_depth")) or 0, 2),
            "b_ms_per_move": rnd(mean(flat("b_ms"))), "b_nps": nps("b"),
            "terminations": {t: sum(g["termination"] == t for g in games) for t in sorted({g["termination"] for g in games})}}


def rating(games, ratings):
    """Maximum-likelihood rating from games against fixed-rated opponents, with a 95% likelihood interval.
    A bound pinned at the grid edge (0 or 4000) means the data do not limit it."""
    pts = [(ratings[g["b"]], g["score"]) for g in games]

    def ll(r):
        return sum(s * math.log(p) + (1 - s) * math.log(1 - p)
                   for o, s in pts for p in [min(max(1 / (1 + 10 ** ((o - r) / 400)), 1e-12), 1 - 1e-12)])

    grid = range(0, 4001, 2)
    best = max(grid, key=ll)
    top = ll(best)
    inside = [r for r in grid if ll(r) >= top - 1.92]
    return {"rating": best, "lo": min(inside), "hi": max(inside), "games": len(pts)}


def load_openings(n):
    return [l.split() for l in OPENINGS.read_text().splitlines()[:n]]


def cmd_openings(args):
    rng = random.Random(args.seed)
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    sf.configure({"Threads": 1})
    seen, out = set(), []
    while len(out) < args.n:
        b = chess.Board()
        for _ in range(rng.randint(4, 8)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over() or b.epd() in seen:
            continue
        cp = sf.analyse(b, chess.engine.Limit(depth=12))["score"].white().score(mate_score=10000)
        if abs(cp) <= 100:
            seen.add(b.epd())
            out.append(" ".join(m.uci() for m in b.move_stack))
    sf.quit()
    OPENINGS.write_text("\n".join(out) + "\n")
    print(f"wrote {len(out)} openings to {OPENINGS}")


def cmd_games(args):
    tools = {"stockfish": args.stockfish, "lc0": args.lc0, "maia_dir": args.maia_dir, "arena": args.arena}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.a.replace(":", "_")
    by_opp = {}
    for opp in args.b:
        jobs = [{"a": args.a, "b": opp, "opening": op, "oi": oi, "color": color, "weights": args.weights,
                 "tools": tools, "base_ms": args.base * 1000, "inc_ms": args.inc * 1000, "move_ms": args.ms}
                for oi, op in enumerate(load_openings(args.games // 2)) for color in (chess.WHITE, chess.BLACK)]
        done = []
        with open(out / f"games_{tag}_vs_{opp.replace(':', '_')}.jsonl", "w") as f, mp.Pool(args.workers) as pool:
            for g in pool.imap_unordered(play, jobs):
                done.append(g)
                f.write(json.dumps(g) + "\n")
                f.flush()
                s = summarize(done)
                print(f"{opp} {len(done)}/{len(jobs)} +{s['w']} -{s['l']} ={s['d']} "
                      f"diff {s['elo_diff']} [{s['elo_lo']}, {s['elo_hi']}]", flush=True)
        by_opp[opp] = done
    report = {"a": args.a, "weights": args.weights, "tc": f"{args.ms} ms/move" if args.ms else f"{args.base}+{args.inc}",
              "opponents": {o: summarize(g) for o, g in by_opp.items()}}
    cb = [g for o, gs in by_opp.items() if o in CHESSBENCH for g in gs]
    if cb:
        report["chessbench_rating"] = rating(cb, CHESSBENCH)
    sf = [g for o, gs in by_opp.items() if o.startswith("sf") for g in gs]
    if sf:
        report["stockfish_uci_elo_rating"] = rating(sf, {o: int(o[2:]) for o in by_opp if o.startswith("sf")})
    print(json.dumps(report, indent=1))
    (out / f"games_{tag}.json").write_text(json.dumps(report, indent=1))


def solve_puzzle(row, player):
    """Lichess rules (as in arena.games.chess_engine): every solver move must match, any mate is accepted."""
    board = chess.Board(row["FEN"])
    line = row["Moves"].split()
    board.push_uci(line[0])
    for k, uci in enumerate(line[1:]):
        if k % 2 == 0:
            move = player(board)
            board.push(move)
            if board.is_checkmate():
                return True
            board.pop()
            if move != chess.Move.from_uci(uci):
                return False
        board.push_uci(uci)
    return True


def first_move(row, player):
    """Kagi llm-chess-puzzles rule: only the first solver move is checked, exact match."""
    board = chess.Board(row["FEN"])
    line = row["Moves"].split()
    board.push_uci(line[0])
    return player(board).uci() == line[1]


def _puzzle(job):
    row, spec, weights, ms, kind = job
    eng = make_engine(spec, weights)
    ok = (first_move if kind == "first" else solve_puzzle)(row, lambda b: eng.search(b, ms)[0])
    return {"id": row["PuzzleId"], "rating": int(row["Rating"]), "rd": int(row.get("RatingDeviation") or 75), "solved": ok}


def glicko2(results, tau=0.5):
    """Sequential Glicko-2 (Glickman 2012), one rating period per puzzle, start 1500/350/0.06.
    Mirrors how Kagi's llm-chess-puzzles rates models against puzzle ratings."""
    mu, phi, sigma = 0.0, 350 / 173.7178, 0.06
    for r in results:
        mu_j, phi_j, s = (r["rating"] - 1500) / 173.7178, max(r["rd"], 10) / 173.7178, float(r["solved"])
        g = 1 / math.sqrt(1 + 3 * phi_j ** 2 / math.pi ** 2)
        e = 1 / (1 + math.exp(-g * (mu - mu_j)))
        v = 1 / (g * g * e * (1 - e))
        delta = v * g * (s - e)
        a = math.log(sigma ** 2)
        f = lambda x: (math.exp(x) * (delta ** 2 - phi ** 2 - v - math.exp(x)) / (2 * (phi ** 2 + v + math.exp(x)) ** 2)
                       - (x - a) / tau ** 2)
        lo = a
        if delta ** 2 > phi ** 2 + v:
            hi = math.log(delta ** 2 - phi ** 2 - v)
        else:
            k = 1
            while f(a - k * tau) < 0:
                k += 1
            hi = a - k * tau
        flo, fhi = f(lo), f(hi)
        while abs(hi - lo) > 1e-6:
            c = lo + (lo - hi) * flo / (fhi - flo)
            fc = f(c)
            if fc * fhi <= 0:
                lo, flo = hi, fhi
            else:
                flo /= 2
            hi, fhi = c, fc
        sigma = math.exp(lo / 2)
        phi_star = math.sqrt(phi ** 2 + sigma ** 2)
        phi = 1 / math.sqrt(1 / phi_star ** 2 + 1 / v)
        mu = mu + phi ** 2 * g * (s - e)
    return round(173.7178 * mu + 1500)


def cmd_puzzles(args):
    import csv
    root = args.puzzles
    sets = {name: ([json.loads(l) for l in open(root / f"{name}.jsonl")][: args.limit], "line") for name in ("test", "daily")}
    if args.kagi:
        sets["kagi"] = (list(csv.DictReader(open(args.kagi, newline="")))[: args.limit], "first")
    report = {"engine": args.a, "ms_per_move": args.ms}
    failures = []
    for name, (rows, kind) in sets.items():
        with mp.Pool(args.workers) as pool:
            res = pool.map(_puzzle, [(r, args.a, args.weights, args.ms, kind) for r in rows])
        failures.extend({"split": name, **r} for r in res if not r["solved"])
        bands = {}
        for lo, hi in ((0, 1500), (1500, 2000), (2000, 9999)):
            sub = [r for r in res if lo <= r["rating"] < hi]
            if sub:
                bands[f"{lo}-{hi if hi < 9999 else ''}"] = {"n": len(sub), "solved": round(sum(r["solved"] for r in sub) / len(sub), 4)}
        report[name] = {"rule": kind, "n": len(res), "solved": sum(r["solved"] for r in res),
                        "rate": round(sum(r["solved"] for r in res) / len(res), 4), "bands": bands}
        if kind == "first":
            report[name]["glicko2"] = glicko2(res)
        print(name, report[name], flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with (Path(args.out) / f"failures_{args.tag or args.a.replace(':', '_')}.jsonl").open("w") as output:
        for failure in failures:
            output.write(json.dumps(failure) + "\n")
    (Path(args.out) / f"puzzles_{args.tag or args.a.replace(':', '_')}.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["openings", "games", "puzzles"])
    ap.add_argument("--weights")
    ap.add_argument("--a", default="nnue:full")
    ap.add_argument("--b", nargs="*", default=["maia1100"])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--base", type=float, default=60, help="seconds per side")
    ap.add_argument("--inc", type=float, default=0.6, help="increment seconds")
    ap.add_argument("--ms", type=int, default=0, help="fixed ms per move for our engine instead of a clock")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stockfish")
    ap.add_argument("--lc0")
    ap.add_argument("--maia-dir")
    ap.add_argument("--arena", help="path to the llm-chess-agentic checkout (for engine4)")
    ap.add_argument("--kagi", help="Kagi llm-chess-puzzles puzzles.csv")
    ap.add_argument("--puzzles", type=Path, default=HERE.parent / "benchmarks" / "arena" / "chess")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag")
    ap.add_argument("--out", default="evidence/chess_nnue")
    args = ap.parse_args()
    {"openings": cmd_openings, "games": cmd_games, "puzzles": cmd_puzzles}[args.what](args)


if __name__ == "__main__":
    main()
