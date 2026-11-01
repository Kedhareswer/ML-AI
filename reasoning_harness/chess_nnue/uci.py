"""depth 5 as a UCI engine, so any chess GUI or harness can run it.

    python -m chess_nnue.uci [--weights PATH]      (run from reasoning_harness/)

Supports: uci, isready, ucinewgame, position (startpos/fen + moves), go
(movetime / wtime btime winc binc / depth), quit.
shortcut: search runs synchronously, so "stop" is ignored until the move is found
(the search always ends at its deadline); add a search thread if a GUI needs ponder/infinite.
"""
import argparse
import sys
from pathlib import Path

import chess

from .engine import Engine, MATE
from .net import NNUE

DEFAULT = Path(__file__).parent.parent / "artifacts" / "chess_nnue" / "chess.nnue"


def budget_ms(board, args):
    """Same clock rule as the benchmarks: a 20th of the clock plus most of the increment."""
    opt = dict(zip(args[::2], args[1::2]))
    if "movetime" in opt:
        return max(10, int(opt["movetime"]) - 20)
    side = "w" if board.turn == chess.WHITE else "b"
    if side + "time" in opt:
        clock, inc = int(opt[side + "time"]), int(opt.get(side + "inc", 0))
        return max(10, min(clock / 20 + inc * 0.75, clock / 2 - 50))
    return 1000


def main(argv=None, inp=sys.stdin, out=sys.stdout):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT))
    a = ap.parse_args(argv)
    nnue = NNUE(a.weights)
    engine, board = Engine(nnue), chess.Board()

    def say(line):
        out.write(line + "\n")
        out.flush()

    for line in inp:
        parts = line.split()
        if not parts:
            continue
        cmd, args = parts[0], parts[1:]
        if cmd == "uci":
            say("id name depth 5")
            say("id author Kedhareswer")
            say("uciok")
        elif cmd == "isready":
            say("readyok")
        elif cmd == "ucinewgame":
            engine = Engine(nnue)
        elif cmd == "position":
            if args[0] == "startpos":
                board, rest = chess.Board(), args[1:]
            else:
                end = args.index("moves") if "moves" in args else len(args)
                board, rest = chess.Board(" ".join(args[1:end])), args[end:]
            for u in rest[1:]:
                board.push_uci(u)
        elif cmd == "go":
            opt = dict(zip(args[::2], args[1::2]))
            move, info = engine.search(board, budget_ms(board, args), int(opt.get("depth", 64)))
            s = info["score"]
            score = f"mate {(MATE - abs(s) + 1) // 2 * (1 if s > 0 else -1)}" if abs(s) >= MATE - 100 else f"cp {s}"
            say(f"info depth {info['depth']} nodes {info['nodes']} time {int(info['ms'])} score {score}")
            say(f"bestmove {move.uci()}")
        elif cmd == "quit":
            break


if __name__ == "__main__":
    main()
