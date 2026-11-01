// Runs LLM Chess Arena's `local/engine-4` (depth 4, 3000 ms, no noise) unchanged,
// one move per stdin line: {"fen": "...", "repeat": ["SAN", ...]} -> "uci".
// `repeat` lists the moves that return to an earlier position, which the arena
// passes as drawsByRepetition. Run with the arena repo's tsx:
//   node <arena>/node_modules/tsx/dist/cli.mjs engine4.mts <arena>
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const arena = process.argv[2];
const { pickEngineMove } = await import(pathToFileURL(join(arena, "src/lib/engine/index.ts")).href);

for await (const line of createInterface({ input: process.stdin })) {
  const { fen, repeat } = JSON.parse(line) as { fen: string; repeat: string[] };
  const skip = new Set(repeat);
  const { move } = pickEngineMove(fen, { depth: 4, maxMs: 3_000, noiseCp: 0, drawsByRepetition: (san: string) => skip.has(san) });
  process.stdout.write(move.uci + "\n");
}
