# tinylm M3 mixture: T1 + Kneser–Ney (PubText v1, bytes)

Status: **NOT READY** (the mixture needs the n-gram tables at inference).

Nothing was retrained: the three T1 runs and the order-7 n-gram from M2 are mixed per byte, p = λ·p_T1 + (1 − λ)·p_n-gram, on M2's exact held-out chunks. Both models first reproduce their M2 scores. λ is fitted on validation; test is scored once. Bits per byte; lower is better.

n-gram alone: **2.1023** (order 7; 6,330,386 table entries, 173.2 MB in memory, against 3.5 MB for T1).

| T1 seed | T1 alone | A: global λ | A: test | A − n-gram (95% CI) | B: test (λ per bucket) | B − n-gram (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2.1938 | 0.42 | **1.9844** | -0.1179 (-0.1280 to -0.1088) | 1.9832 | -0.1191 (-0.1285 to -0.1100) |
| 1 | 2.1904 | 0.42 | **1.9870** | -0.1153 (-0.1241 to -0.1063) | 1.9858 | -0.1165 (-0.1255 to -0.1084) |
| 2 | 2.1845 | 0.43 | **1.9841** | -0.1182 (-0.1275 to -0.1095) | 1.9831 | -0.1192 (-0.1284 to -0.1105) |

**Headline (A): the T1 + n-gram mixture scores 1.984–1.987 against the n-gram's 2.102**: better for every seed, with every 95% interval below zero.
T1 on its own still loses to the n-gram; the gain comes from combining two models that make different mistakes.

Variant B, λ by how often the n-gram saw the context (seed 0):

| Context seen in training | Share of test bytes | λ (weight on T1) |
|---|---:|---:|
| 0 times | 8.5% | 0.50 |
| 1–3 times | 6.2% | 0.49 |
| 4–15 times | 10.1% | 0.41 |
| 16–63 times | 15.5% | 0.33 |
| 64+ times | 59.7% | 0.40 |

