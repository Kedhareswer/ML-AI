"""Alpha-beta search over python-chess boards, with a pluggable evaluator.

search="full":  iterative deepening, aspiration windows, PVS, transposition
                table, killers + history, null move, late move reductions,
                check extension, quiescence with MVV-LVA.
search="plain": iterative deepening alpha-beta + quiescence, MVV-LVA only
                (the baseline for the ablation).
Both stop at a deadline and return the best move of the last finished depth.
"""
import time

import chess

from .net import NNUE, code_at

MATE = 30000
INF = 32000
VAL = [0, 100, 320, 330, 500, 900, 0]

# Simplified Evaluation Function piece-square tables (white's view, rank 8 first).
_PST_TEXT = {
    1: "0 0 0 0 0 0 0 0 50 50 50 50 50 50 50 50 10 10 20 30 30 20 10 10 5 5 10 25 25 10 5 5 "
       "0 0 0 20 20 0 0 0 5 -5 -10 0 0 -10 -5 5 5 10 10 -20 -20 10 10 5 0 0 0 0 0 0 0 0",
    2: "-50 -40 -30 -30 -30 -30 -40 -50 -40 -20 0 0 0 0 -20 -40 -30 0 10 15 15 10 0 -30 -30 5 15 20 20 15 5 -30 "
       "-30 0 15 20 20 15 0 -30 -30 5 10 15 15 10 5 -30 -40 -20 0 5 5 0 -20 -40 -50 -40 -30 -30 -30 -30 -40 -50",
    3: "-20 -10 -10 -10 -10 -10 -10 -20 -10 0 0 0 0 0 0 -10 -10 0 5 10 10 5 0 -10 -10 5 5 10 10 5 5 -10 "
       "-10 0 10 10 10 10 0 -10 -10 10 10 10 10 10 10 -10 -10 5 0 0 0 0 5 -10 -20 -10 -10 -10 -10 -10 -10 -20",
    4: "0 0 0 0 0 0 0 0 5 10 10 10 10 10 10 5 -5 0 0 0 0 0 0 -5 -5 0 0 0 0 0 0 -5 "
       "-5 0 0 0 0 0 0 -5 -5 0 0 0 0 0 0 -5 -5 0 0 0 0 0 0 -5 0 0 0 5 5 0 0 0",
    5: "-20 -10 -10 -5 -5 -10 -10 -20 -10 0 0 0 0 0 0 -10 -10 0 5 5 5 5 0 -10 -5 0 5 5 5 5 0 -5 "
       "0 0 5 5 5 5 0 -5 -10 5 5 5 5 5 0 -10 -10 0 5 0 0 0 0 -10 -20 -10 -10 -5 -5 -10 -10 -20",
    6: "-30 -40 -40 -50 -50 -40 -40 -30 -30 -40 -40 -50 -50 -40 -40 -30 -30 -40 -40 -50 -50 -40 -40 -30 "
       "-30 -40 -40 -50 -50 -40 -40 -30 -20 -30 -30 -40 -40 -30 -30 -20 -10 -20 -20 -20 -20 -20 -20 -10 "
       "20 20 0 0 0 0 20 20 20 30 10 0 0 10 30 20",
}
# PST[code][sq] = signed white-POV value of that piece on sq (material included).
PST = [[0] * 64 for _ in range(13)]
for _pt, _txt in _PST_TEXT.items():
    _vals = [int(v) for v in _txt.split()]
    for _sq in range(64):
        _w = _vals[(7 - _sq // 8) * 8 + _sq % 8]
        _b = _vals[(_sq // 8) * 8 + _sq % 8]
        PST[_pt][_sq] = VAL[_pt] + _w
        PST[_pt + 6][_sq] = -(VAL[_pt] + _b)


class PST_Eval:
    """Material + piece-square tables; state is the white-POV score."""

    def refresh(self, board):
        return sum(PST[code_at(board, sq)][sq] for sq in chess.SquareSet(board.occupied))

    def push(self, board, move, s):
        mover = 0 if board.turn == chess.WHITE else 1
        fr, to = move.from_square, move.to_square
        code = code_at(board, fr)
        s -= PST[code][fr]
        s += PST[move.promotion + 6 * mover if move.promotion else code][to]
        if board.is_en_passant(move):
            cs = to - 8 if mover == 0 else to + 8
            s -= PST[7 - 6 * mover][cs]
        elif board.is_castling(move):
            rank, rook = (0, 4) if mover == 0 else (56, 10)
            rf, rt = (rank + 7, rank + 5) if chess.square_file(to) == 6 else (rank, rank + 3)
            s += PST[rook][rt] - PST[rook][rf]
        else:
            s -= PST[code_at(board, to)][to]
        return s

    def evaluate(self, board, s):
        return s if board.turn == chess.WHITE else -s


class Timeout(Exception):
    pass


def _mvv_lva(board, m):
    victim = board.piece_type_at(m.to_square) or 1
    return 10 * victim - board.piece_type_at(m.from_square)


class Engine:
    def __init__(self, evaluator, search="full", tt_size=1 << 17):
        self.ev = evaluator
        self.full = search == "full"
        self.tt_size = tt_size
        self.tt = {}
        self.evals = {}

    # --- helpers -------------------------------------------------------------
    def _check_time(self):
        self.nodes += 1
        # stop once a root move has a searched score; past the hard limit, stop regardless
        if self.nodes & 1023 == 0:
            now = time.perf_counter()
            if (now > self.deadline and (self.done or self.root_best)) or now > self.hard_deadline:
                raise Timeout

    def _order(self, board, moves, tt_move, ply):
        killers = self.killers[ply] if ply < len(self.killers) else ()
        hist = self.history
        turn = board.turn

        def key(m):
            if m == tt_move:
                return -10_000_000
            if board.is_capture(m):
                return -1_000_000 - _mvv_lva(board, m)
            if m.promotion:
                return -900_000
            if self.full and m in killers:
                return -800_000
            return -hist.get((turn, m.from_square, m.to_square), 0) if self.full else 0

        moves.sort(key=key)
        return moves

    # --- search --------------------------------------------------------------
    def qsearch(self, board, state, alpha, beta, ply, qply=0):
        self._check_time()
        in_check = qply < 4 and board.is_check()  # deep in quiescence, a check is just stood on
        if not in_check:
            key = board._transposition_key()
            stand = self.evals.get(key)
            if stand is None:
                stand = self.ev.evaluate(board, state)
                if len(self.evals) >= self.tt_size:
                    self.evals.clear()
                self.evals[key] = stand
            if stand >= beta:
                return stand
            if stand > alpha:
                alpha = stand
            moves = list(board.generate_legal_captures())
            if not moves:
                return alpha
            moves.sort(key=lambda m: -_mvv_lva(board, m))
        else:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
            moves = self._order(board, moves, None, ply)
        for m in moves:
            if not in_check and not m.promotion:
                victim = VAL[board.piece_type_at(m.to_square) or 1]
                if stand + victim + 200 < alpha:
                    continue  # delta pruning
                if victim < VAL[board.piece_type_at(m.from_square)] and board.is_attacked_by(not board.turn, m.to_square):
                    continue  # likely losing capture
            child = self.ev.push(board, m, state)
            board.push(m)
            score = -self.qsearch(board, child, -beta, -alpha, ply + 1, qply + 1)
            board.pop()
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    def negamax(self, board, state, depth, alpha, beta, ply, null_ok=True):
        key = board._transposition_key()
        if ply and (board.halfmove_clock >= 100 or key in self.seen or key in self.path):
            return 0
        in_check = board.is_check()
        if in_check:
            depth += 1
        if depth <= 0:
            return self.qsearch(board, state, alpha, beta, ply)
        self._check_time()
        pv_node = beta - alpha > 1
        tt_move = None
        if self.full:
            e = self.tt.get(key)
            if e is not None:
                d, flag, val, tt_move = e
                if d >= depth and not pv_node and ply:
                    if flag == 0 or (flag == 1 and val >= beta) or (flag == 2 and val <= alpha):
                        return val
            if (null_ok and not pv_node and not in_check and depth >= 3 and ply
                    and self._has_pieces(board) and self.ev.evaluate(board, state) >= beta):
                board.push(chess.Move.null())
                self.path.append(None)
                score = -self.negamax(board, state, depth - 1 - (2 + depth // 6), -beta, -beta + 1, ply + 1, False)
                self.path.pop()
                board.pop()
                if score >= beta:
                    return beta if score >= MATE - 1000 else score
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        # at the root, last iteration's best move is searched first
        moves = self._order(board, moves, self.prev_best if ply == 0 else tt_move, ply)
        best, best_move, a0 = -INF, moves[0], alpha
        for i, m in enumerate(moves):
            quiet = not board.is_capture(m) and not m.promotion
            child = self.ev.push(board, m, state)
            board.push(m)
            self.path.append(key)
            if i == 0 or not self.full:
                score = -self.negamax(board, child, depth - 1, -beta, -alpha, ply + 1)
            else:
                r = 0
                if depth >= 3 and i >= 3 and quiet and not in_check and not board.is_check():
                    r = 1 + (i >= 8) + (depth >= 6)
                    if pv_node:
                        r -= 1
                score = -self.negamax(board, child, depth - 1 - r, -alpha - 1, -alpha, ply + 1)
                if score > alpha and r:
                    score = -self.negamax(board, child, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.negamax(board, child, depth - 1, -beta, -alpha, ply + 1)
            self.path.pop()
            board.pop()
            if ply == 0 and score > alpha:
                # only a move that beats the window counts, so an unfinished
                # iteration never replaces the last best with an unproven move
                self.root_best = m
            if score > best:
                best, best_move = score, m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if self.full and quiet:
                    ks = self.killers[ply]
                    if m not in ks:
                        ks.insert(0, m)
                        del ks[2:]
                    hk = (board.turn, m.from_square, m.to_square)
                    self.history[hk] = self.history.get(hk, 0) + depth * depth
                break
        if self.full:
            flag = 1 if best >= beta else (2 if best <= a0 else 0)
            if len(self.tt) >= self.tt_size:
                self.tt.clear()
            self.tt[key] = (depth, flag, best, best_move)
        return best

    def _has_pieces(self, board):
        us = board.occupied_co[board.turn]
        return bool(us & ~(board.pawns | board.kings))

    # --- driver --------------------------------------------------------------
    def search(self, board, max_ms=1000, max_depth=64):
        """Return (move, info) for board; board is restored afterwards."""
        board = board.copy()
        self.deadline = time.perf_counter() + max_ms / 1000
        self.hard_deadline = self.deadline + max_ms / 4000
        self.nodes = 0
        self.killers = [[] for _ in range(128)]
        self.history = {}
        self.path = []
        # positions already on the board (game history) count as repetitions
        self.seen = set()
        tmp = board.copy()
        while tmp.move_stack:
            tmp.pop()
            self.seen.add(tmp._transposition_key())
        state = self.ev.refresh(board)
        legal = list(board.legal_moves)
        self.killers = [[] for _ in range(128)]
        best, score, self.done = self._order(board, legal, None, 0)[0], 0, 0
        self.root_best = self.prev_best = None
        t0 = time.perf_counter()
        try:
            for depth in range(1, max_depth + 1):
                self.root_best = None
                if self.full and depth >= 4:
                    window = 40
                    while True:
                        lo, hi = score - window, score + window
                        s = self._root(board, state, depth, lo, hi)
                        if lo < s < hi:
                            break
                        window *= 4
                        if window > 2000:
                            s = self._root(board, state, depth, -INF, INF)
                            break
                else:
                    s = self._root(board, state, depth, -INF, INF)
                score, self.done = s, depth
                best = self.prev_best = self.root_best or best
                if abs(score) >= MATE - 100 or len(legal) == 1:
                    break
        except Timeout:
            if self.root_best is not None:
                best = self.root_best
        ms = (time.perf_counter() - t0) * 1000
        return best, {"depth": self.done, "nodes": self.nodes, "score": score, "ms": ms}

    def _root(self, board, state, depth, alpha, beta):
        return self.negamax(board, state, depth, alpha, beta, 0)


def load_engine(weights=None, search="full"):
    return Engine(NNUE(weights) if weights else PST_Eval(), search)
