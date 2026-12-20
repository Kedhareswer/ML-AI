# tango held-out benchmark

300 puzzles never seen in training. Every answer is checked by an independent rule verifier.

| Method | Solved | 95% CI | Mean states | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| One network pass, no rules | 123/300 (41.0%) | 35.58–46.65% | 0.0 | 2.01 | 2.42 |
| Network picks every move, rules block illegal moves, no backtracking | 279/300 (93.0%) | 89.54–95.38% | 29.84 | 58.5 | 65.84 |
| Same, random-initialised network (control) | 0/300 (0.0%) | 0–1.26% | 23.67 | 48.34 | 55.59 |
| Backtracking ordered by the trained network | 300/300 (100.0%) | 98.74–100.0% | 32.9 | 57.25 | 68.74 |
| Backtracking ordered by a random network (control) | 300/300 (100.0%) | 98.74–100.0% | 64.37 | 72.78 | 356.13 |
| Classical backtracking, no network (baseline) | 300/300 (100.0%) | 98.74–100.0% | 71.12 | 5.81 | 29.58 |
