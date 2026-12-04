// Runs the arena's TypeScript port of this engine (local/neural, "depth 5"),
// one move per stdin line: {"fen": "...", "history": [FEN, ...], "ms": 1000} ->
// {"uci": "...", "depth": d, "nodes": n, "score": cp}. Run with the arena repo's tsx:
//   node <arena>/node_modules/tsx/dist/cli.mjs depth5.mts <arena>
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { join } from "node:path";
import { readFileSync } from "node:fs";

const arena = process.argv[2];
const { Depth5, loadNet } = await import(pathToFileURL(join(arena, "src/lib/neural/index.ts")).href);
const { Position } = await import(pathToFileURL(join(arena, "src/lib/engine/position.ts")).href);
const engine = new Depth5(loadNet(readFileSync(join(arena, "src/lib/neural/depth5.nnue"))));

for await (const line of createInterface({ input: process.stdin })) {
  const { fen, history, ms } = JSON.parse(line) as { fen: string; history: string[]; ms: number };
  const { move, info } = engine.search(fen, history, ms);
  process.stdout.write(JSON.stringify({ uci: Position.uci(move), ...info }) + "\n");
}
