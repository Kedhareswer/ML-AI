"""Board packing and NNUE feature indices, shared by the trainer and the engine.

Square numbering follows python-chess: a1 = 0, h8 = 63.
Piece codes: 0 empty, 1-6 white P N B R Q K, 7-12 black P N B R Q K.

A feature is (king bucket, piece relative to the perspective, square), with the
board seen from the perspective's side (black flips ranks) and mirrored so the
perspective's own king is always on files a-d.
"""
import numpy as np

N_BUCKETS = 12
N_FEATURES = 768 * N_BUCKETS

# Bucket of the perspective's own king on its (oriented, mirrored) square.
# Rank 1 gets one bucket per file, ranks 2-4 one per pair of files, ranks 5-8 two.
_rows = [[0, 1, 2, 3], [4, 4, 5, 5], [6, 6, 7, 7], [8, 8, 9, 9]] + [[10, 10, 11, 11]] * 4
BUCKET = np.zeros(64, np.int64)
for r in range(8):
    for f in range(8):
        BUCKET[r * 8 + f] = _rows[r][f if f < 4 else 7 - f]

_PIECES = "PNBRQKpnbrqk"


def pack_fen(fen):
    """FEN -> (32 packed bytes, side to move 0/1)."""
    board, stm = fen.split()[:2]
    codes = np.zeros(64, np.uint8)
    for i, row in enumerate(board.split("/")):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                codes[(7 - i) * 8 + f] = _PIECES.index(ch) + 1
                f += 1
    return codes[0::2] | (codes[1::2] << 4), 0 if stm == "w" else 1


def unpack(packed):
    """(B, 32) packed bytes -> (B, 64) piece codes."""
    out = np.empty((len(packed), 64), np.uint8)
    out[:, 0::2] = packed & 15
    out[:, 1::2] = packed >> 4
    return out


def batch_features(codes, stm):
    """(B, 64) codes and (B,) side to move -> flat indices and offsets for both perspectives.

    Returns (us_idx, them_idx, offsets): the side to move's features, the other
    side's features, and the start of each position in both flat arrays.
    """
    b, sq = np.nonzero(codes)
    code = codes[b, sq].astype(np.int64) - 1
    color, ptype = code // 6, code % 6
    ksq = np.empty((len(codes), 2), np.int64)
    kb, ks = np.nonzero(codes == 6)
    ksq[kb, 0] = ks
    kb, ks = np.nonzero(codes == 12)
    ksq[kb, 1] = ks
    per = []
    for persp in (stm.astype(np.int64)[b], 1 - stm.astype(np.int64)[b]):
        flip = persp * 56
        k = ksq[b, persp] ^ flip
        mirror = np.where(k % 8 >= 4, 7, 0)
        rel = (color != persp).astype(np.int64)
        per.append(BUCKET[k ^ mirror] * 768 + (rel * 6 + ptype) * 64 + (sq ^ flip ^ mirror))
    offsets = np.searchsorted(b, np.arange(len(codes)))
    return per[0], per[1], offsets
