"""depth 5 as a lichess-bot "homemade" engine.

lichess-bot (https://github.com/lichess-bot-devs/lichess-bot) imports this class
from its homemade.py; it only runs inside a lichess-bot checkout (lib.engine_wrapper).
Set the weights path with DEPTH5_WEIGHTS (default: artifacts/chess_nnue/chess.nnue here).
"""
import os
from pathlib import Path

import chess
from chess.engine import PlayResult
from lib.engine_wrapper import MinimalEngine

from chess_nnue.engine import Engine
from chess_nnue.net import NNUE

WEIGHTS = os.environ.get("DEPTH5_WEIGHTS", str(Path(__file__).parent.parent / "artifacts" / "chess_nnue" / "chess.nnue"))


def think_ms(board, limit):
    """Same budget as the benchmarks: a 20th of the clock plus most of the increment, capped at 3 s."""
    if isinstance(limit.time, (int, float)):
        return min(3000, max(50, limit.time * 1000 * 0.9))
    white = board.turn == chess.WHITE
    clock = (limit.white_clock if white else limit.black_clock) or 60
    inc = (limit.white_inc if white else limit.black_inc) or 0
    return min(3000, max(50, min(clock * 1000 / 20 + inc * 750, clock * 1000 / 2 - 50)))


class Depth5(MinimalEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.depth5 = Engine(NNUE(WEIGHTS))  # self.engine belongs to lichess-bot

    def search(self, board, time_limit, ponder, draw_offered, root_moves):
        move, info = self.depth5.search(board, think_ms(board, time_limit))
        if isinstance(root_moves, list) and move not in root_moves:
            move = root_moves[0]
        return PlayResult(move, None, info={"depth": info["depth"], "nodes": info["nodes"],
                                             "score": chess.engine.PovScore(chess.engine.Cp(info["score"]), board.turn)})
