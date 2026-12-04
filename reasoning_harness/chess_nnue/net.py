"""NNUE weights file and numpy inference with an incremental accumulator.

Network: 9216 inputs (768 piece-squares x 12 king buckets) -> 256 per
perspective (int16, SCReLU) -> 512 -> 32 -> 32 -> 1 (float32, clipped ReLU).
The output times SCALE is centipawns for the side to move.

File layout (little endian):
  magic b"NNUE" | version u32 | n_features u32 | ft u32 | l1 u32 | l2 u32 |
  payload length u64 | sha256(payload) 32 bytes | payload
payload: ft_w int16 [n_features, ft] | ft_b int16 [ft] | w1 f32 [l1, 2ft] |
  b1 f32 [l1] | w2 f32 [l2, l1] | b2 f32 [l2] | w3 f32 [l2] | b3 f32 [1]
"""
import hashlib
import struct

import chess
import numpy as np

from .features import BUCKET, N_FEATURES

MAGIC, VERSION = b"NNUE", 1
QA = 255
SCALE = 400
FT, L1, L2 = 256, 32, 32
_HEAD = struct.Struct("<4sIIIIIQ32s")


def _layout(nf, ft, l1, l2):
    return [("ft_w", np.int16, (nf, ft)), ("ft_b", np.int16, (ft,)),
            ("w1", np.float32, (l1, 2 * ft)), ("b1", np.float32, (l1,)),
            ("w2", np.float32, (l2, l1)), ("b2", np.float32, (l2,)),
            ("w3", np.float32, (l2,)), ("b3", np.float32, (1,))]


def save(path, p):
    payload = b"".join(np.ascontiguousarray(p[k], dt).tobytes() for k, dt, _ in _layout(N_FEATURES, FT, L1, L2))
    with open(path, "wb") as f:
        f.write(_HEAD.pack(MAGIC, VERSION, N_FEATURES, FT, L1, L2, len(payload), hashlib.sha256(payload).digest()))
        f.write(payload)


def load(path):
    blob = open(path, "rb").read()
    if len(blob) < _HEAD.size:
        raise ValueError("weights file too short")
    magic, ver, nf, ft, l1, l2, size, digest = _HEAD.unpack_from(blob)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"bad header: magic {magic!r} version {ver}")
    if (nf, ft, l1, l2) != (N_FEATURES, FT, L1, L2):
        raise ValueError(f"unexpected shapes {(nf, ft, l1, l2)}")
    payload = blob[_HEAD.size:]
    if len(payload) != size or hashlib.sha256(payload).digest() != digest:
        raise ValueError("weights checksum mismatch")
    out, off = {}, 0
    for k, dt, shape in _layout(nf, ft, l1, l2):
        n = int(np.prod(shape)) * np.dtype(dt).itemsize
        out[k] = np.frombuffer(payload, dt, count=int(np.prod(shape)), offset=off).reshape(shape)
        off += n
    return out


def _index_table():
    """IDX[p][king_sq][code][sq] -> feature index for perspective p (0 white, 1 black)."""
    t = [[[[0] * 64 for _ in range(13)] for _ in range(64)] for _ in range(2)]
    for p in range(2):
        flip = 56 * p
        for k in range(64):
            kk = k ^ flip
            m = 7 if kk % 8 >= 4 else 0
            base = int(BUCKET[kk ^ m]) * 768
            for code in range(1, 13):
                color, ptype = (code - 1) // 6, (code - 1) % 6
                rel = 6 * (color != p) + ptype
                for sq in range(64):
                    t[p][k][code][sq] = base + rel * 64 + (sq ^ flip ^ m)
    return t


IDX = _index_table()


def code_at(board, sq):
    pt = board.piece_type_at(sq)
    if pt is None:
        return 0
    return pt + (0 if board.color_at(sq) else 6)


class NNUE:
    """Evaluator: state is (white-perspective acc, black-perspective acc) as float32 arrays."""

    def __init__(self, path):
        p = load(path)
        # float32 holds these integer sums exactly (|sum| < 2**24), so incremental == refresh
        self.ft_w = p["ft_w"].astype(np.float32)
        self.ft_b = p["ft_b"].astype(np.float32)
        self.w1 = p["w1"] * np.float32(1.0 / (QA * QA))
        self.b1, self.w2, self.b2, self.w3 = p["b1"], p["w2"], p["b2"], p["w3"]
        self.b3 = float(p["b3"][0])

    def _persp(self, board, p):
        k = board.king(chess.WHITE if p == 0 else chess.BLACK)
        tab = IDX[p][k]
        idx = [tab[code_at(board, sq)][sq] for sq in chess.SquareSet(board.occupied)]
        return self.ft_b + self.ft_w[idx].sum(0)

    def refresh(self, board):
        return (self._persp(board, 0), self._persp(board, 1))

    def push(self, board, move, state):
        """New state for board after move (board is still before the move)."""
        mover = 0 if board.turn == chess.WHITE else 1
        fr, to = move.from_square, move.to_square
        code = code_at(board, fr)
        adds, subs = [(code, to) if not move.promotion else (move.promotion + 6 * mover, to)], [(code, fr)]
        if board.is_en_passant(move):
            subs.append((7 - 6 * mover, to - 8 if mover == 0 else to + 8))
        elif board.is_castling(move):
            rank = 0 if mover == 0 else 56
            rook = 4 + 6 * mover
            if chess.square_file(to) == 6:
                subs.append((rook, rank + 7)), adds.append((rook, rank + 5))
            else:
                subs.append((rook, rank)), adds.append((rook, rank + 3))
        else:
            cap = code_at(board, to)
            if cap:
                subs.append((cap, to))
        new = [None, None]
        for p in range(2):
            if p == mover and code in (6, 12):
                continue
            tab = IDX[p][board.king(chess.WHITE if p == 0 else chess.BLACK)]
            a = state[p]
            for c, s in adds:
                a = a + self.ft_w[tab[c][s]]
            for c, s in subs:
                a = a - self.ft_w[tab[c][s]]
            new[p] = a
        if new[mover] is None:
            board.push(move)
            new[mover] = self._persp(board, mover)
            board.pop()
        return tuple(new)

    def evaluate(self, board, state):
        stm = 0 if board.turn == chess.WHITE else 1
        x = np.minimum(np.maximum(np.concatenate((state[stm], state[1 - stm])), 0), QA)
        h = np.minimum(np.maximum(self.w1 @ (x * x) + self.b1, 0), 1)
        h = np.minimum(np.maximum(self.w2 @ h + self.b2, 0), 1)
        return int((float(self.w3 @ h) + self.b3) * SCALE)
