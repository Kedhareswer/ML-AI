"""NNUE weights file, evaluator and search for the chess_nnue engine."""
import random
import tempfile
import time
import unittest
from pathlib import Path

import chess
import numpy as np

from chess_nnue import net
from chess_nnue.engine import Engine, PST_Eval
from chess_nnue.features import N_FEATURES, batch_features, pack_fen, unpack

TRAINED = Path(__file__).parent.parent / "artifacts" / "chess_nnue" / "chess.nnue"


def random_weights(path, seed=0):
    rng = np.random.default_rng(seed)
    net.save(path, {
        "ft_w": rng.integers(-60, 60, (N_FEATURES, net.FT)).astype(np.int16),
        "ft_b": rng.integers(0, 40, net.FT).astype(np.int16),
        "w1": rng.normal(0, 0.05, (net.L1, 2 * net.FT)).astype(np.float32), "b1": np.zeros(net.L1, np.float32),
        "w2": rng.normal(0, 0.2, (net.L2, net.L1)).astype(np.float32), "b2": np.zeros(net.L2, np.float32),
        "w3": rng.normal(0, 0.2, net.L2).astype(np.float32), "b3": np.zeros(1, np.float32)})


def random_positions(n, seed=0, plies=(4, 60)):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(*plies)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            out.append(b)
    return out


class NNUETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "w.nnue"
        random_weights(cls.path)
        cls.nn = net.NNUE(TRAINED if TRAINED.exists() else cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loader_rejects_corrupt_files(self):
        blob = self.path.read_bytes()
        bad = Path(self.tmp.name) / "bad.nnue"
        for broken in (b"XXXX" + blob[4:], blob[:-1], blob[:100] + bytes([blob[100] ^ 1]) + blob[101:], blob[:10]):
            bad.write_bytes(broken)
            with self.assertRaises(ValueError):
                net.load(bad)
        net.load(self.path)

    def test_colour_flip_symmetry(self):
        for b in random_positions(30, seed=1):
            m = b.mirror()
            self.assertEqual(self.nn.evaluate(b, self.nn.refresh(b)), self.nn.evaluate(m, self.nn.refresh(m)))

    def test_incremental_accumulator_equals_refresh(self):
        rng = random.Random(2)
        pst = PST_Eval()
        for _ in range(20):
            b = chess.Board()
            stack = [(self.nn.refresh(b), pst.refresh(b))]
            for _ in range(150):
                moves = list(b.legal_moves)
                if not moves:
                    break
                if b.move_stack and rng.random() < 0.3:  # unmake
                    b.pop()
                    stack.pop()
                else:
                    m = rng.choice(moves)
                    s, p = stack[-1]
                    stack.append((self.nn.push(b, m, s), pst.push(b, m, p)))
                    b.push(m)
                s, p = stack[-1]
                r = self.nn.refresh(b)
                self.assertTrue(np.array_equal(s[0], r[0]) and np.array_equal(s[1], r[1]), b.fen())
                self.assertEqual(p, pst.refresh(b), b.fen())

    def test_batch_features_match_engine_indices(self):
        for b in random_positions(10, seed=3):
            packed, stm = pack_fen(b.fen())
            us, them, off = batch_features(unpack(packed[None]), np.array([stm]))
            persp = 0 if b.turn == chess.WHITE else 1
            for p, idx in ((persp, us), (1 - persp, them)):
                tab = net.IDX[p][b.king(chess.WHITE if p == 0 else chess.BLACK)]
                want = sorted(tab[net.code_at(b, sq)][sq] for sq in chess.SquareSet(b.occupied))
                self.assertEqual(sorted(idx.tolist()), want)

    def test_search_returns_legal_move_within_deadline(self):
        eng = Engine(self.nn)
        for b in random_positions(20, seed=4):
            t0 = time.perf_counter()
            move, info = eng.search(b, 300)
            self.assertIn(move, b.legal_moves)
            # hard stop is at 1.25x the budget; the clock is read every 1024 nodes, slower on a busy CPU
            self.assertLess((time.perf_counter() - t0) * 1000, 300 * 1.25 + 300)
            self.assertGreater(info["nodes"], 0)

    def test_unfinished_iteration_keeps_proven_move(self):
        # plain search finishes depth 4 here and runs out of time in depth 5; it
        # used to play the first capture tried in depth 5 (Nxg5, losing a knight)
        b = chess.Board("r1bqkb1r/ppp2p2/2n2n1p/4p1p1/P5P1/5P1N/1PPBP2P/RN1QKB1R w KQkq - 2 8")
        self.assertNotEqual(Engine(PST_Eval(), "plain").search(b, 1500)[0], chess.Move.from_uci("h3g5"))

    def test_uci_engine_plays_legal_moves(self):
        import sys
        import chess.engine
        root = Path(__file__).parent.parent
        uci = chess.engine.SimpleEngine.popen_uci([sys.executable, "-m", "chess_nnue.uci", "--weights", str(self.path)], cwd=root)
        try:
            self.assertEqual(uci.id["name"], "depth 5")
            board = chess.Board()
            for _ in range(6):
                move = uci.play(board, chess.engine.Limit(time=0.2)).move
                self.assertIn(move, board.legal_moves)
                board.push(move)
            mate = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
            self.assertEqual(uci.play(mate, chess.engine.Limit(white_clock=5, black_clock=5)).move, chess.Move.from_uci("a1a8"))
        finally:
            uci.quit()

    def test_finds_mate_in_one(self):
        b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        for eng in (Engine(self.nn), Engine(PST_Eval(), "plain")):
            self.assertEqual(eng.search(b, 500)[0], chess.Move.from_uci("a1a8"))


if __name__ == "__main__":
    unittest.main()
