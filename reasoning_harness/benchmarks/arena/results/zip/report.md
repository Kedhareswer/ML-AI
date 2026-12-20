# zip held-out benchmark

300 puzzles never seen in training. Every answer is checked by an independent rule verifier.

| Method | Solved | 95% CI | Mean states | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Network picks every move, rules block illegal moves, no backtracking | 231/300 (77.0%) | 71.91–81.4% | 37.88 | 68.52 | 93.62 |
| Same, random-initialised network (control) | 0/300 (0.0%) | 0–1.26% | 9.84 | 18.48 | 43.46 |
| Backtracking ordered by the trained network | 300/300 (100.0%) | 98.74–100.0% | 51.25 | 96.09 | 190.2 |
| Backtracking ordered by a random network (control) | 300/300 (100.0%) | 98.74–100.0% | 117.21 | 154.75 | 601.76 |
| Classical backtracking, no network (baseline) | 300/300 (100.0%) | 98.74–100.0% | 105.26 | 5.14 | 24.55 |
