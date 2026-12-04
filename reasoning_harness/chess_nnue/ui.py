"""Play the engine in a browser: python -m chess_nnue.ui --weights artifacts/chess_nnue/chess.nnue"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import chess
import chess.svg

from .engine import Engine
from .net import NNUE

PAGE = Path(__file__).with_name("ui.html")
# python-chess ships the cburnett piece set; serve it so pieces look the same on every OS
PIECES = {s: chess.svg.piece(chess.Piece.from_symbol(s)).encode() for s in "PNBRQKpnbrqk"}


def state(board, sans):
    out = board.outcome(claim_draw=True)
    check = chess.square_name(board.king(board.turn)) if board.is_check() else None
    return {"fen": board.fen(), "sans": sans, "turn": "white" if board.turn else "black", "check": check,
            "legal": [m.uci() for m in board.legal_moves],
            "result": out.result() if out else None,
            "reason": out.termination.name.lower().replace("_", " ") if out else None}


def handle(engine, lock, payload):
    moves = payload.get("moves", [])
    if not isinstance(moves, list) or len(moves) > 600:
        raise ValueError("moves must be a list of at most 600 UCI moves")
    board, sans = chess.Board(), []
    for u in moves:
        m = chess.Move.from_uci(str(u))
        if m not in board.legal_moves:
            raise ValueError(f"illegal move {u}")
        sans.append(board.san(m))
        board.push(m)
    reply = None
    if payload.get("think") and not board.is_game_over(claim_draw=True):
        ms = min(max(int(payload.get("ms", 1000)), 100), 3000)
        with lock:
            move, info = engine.search(board, ms)
        reply = {"uci": move.uci(), "san": board.san(move), **info}
        sans.append(reply["san"])
        board.push(move)
    return {"reply": reply, **state(board, sans)}


def serve(weights, port=7863, host="127.0.0.1"):
    engine, lock = Engine(NNUE(weights)), Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, value, ctype="application/json"):
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path.startswith("/piece/") and path[7:-4] in PIECES and path.endswith(".svg"):
                return self.send(200, PIECES[path[7:-4]], "image/svg+xml")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            # https when served behind a TLS proxy (Hugging Face Spaces)
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host"):
                return self.send(403, {"error": "cross-origin requests are disabled"})
            if self.path != "/api/play":
                return self.send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 65536:
                    raise ValueError("expected a small JSON body")
                self.send(200, handle(engine, lock, json.loads(self.rfile.read(n))))
            except (ValueError, TypeError, AttributeError) as e:
                self.send(400, {"error": str(e)})

    print(f"depth 5 UI on http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="artifacts/chess_nnue/chess.nnue")
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    serve(a.weights, a.port, a.host)


if __name__ == "__main__":
    main()
