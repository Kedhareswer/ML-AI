# tinylm M2, rung T1: more data versus a bigger model

Status: **NOT READY**.

Every model makes about one pass over its training prefix with M1's recipe (AdamW 3e-3, batch 32). Scored on M1's exact held-out chunks (checksums verified). Test bits per byte; lower is better.

| | 7 MB of training text | 20 MB of training text |
|---|---:|---:|
| Kneser–Ney (best order ≤ 7) | 2.236 (order 7) | 2.102 (order 7) |
| T0, 389,536 parameters, context 48 | 2.457 (2.451–2.462) | 2.272 |
| T1, 875,264 parameters, context 128 | not run | 2.189 (2.184–2.194) |

- **More data, same model** (T0, 7 → 20 MB): 0.184 bits per byte better.
- **Bigger model, same data** (T0 → T1 on 20 MB): 0.083 bits per byte better.
- **Against the n-gram on 20 MB:** the best transformer loses to it (2.189 vs 2.102).

| Model | Parameters | Seeds | Steps | Bytes seen / parameter | Scoring stride | Validation bpb | Test bpb | Test bits/char | Own training text bpb | Training time per seed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| t0_20mb | 389,536 | [0] | 13,021 | 51.3 | 1 | 2.376 | 2.272 | 2.282 | 2.136 | 394 s |
| t1_20mb | 875,264 | [0, 1, 2] | 4,883 | 22.9 | 16 | 2.296 (2.285–2.304) | 2.189 (2.184–2.194) | 2.199 (2.193–2.203) | 2.044 (2.035–2.049) | 1,050, 23,284, 4,256 s |

Own-training-text scores use seeded chunks of each model's training prefix. A gap between them and the held-out score mixes memorisation with the training books differing from the held-out books.
Training times are wall-clock per seed. A seed far slower than the others was most likely slowed by the computer sleeping or throttling, not by the model.
With scoring stride s, each scored byte sees at least context − s bytes of history (stride 16 for context 128 leaves at least 112 bytes, more than T0 or the n-gram use).

Kneser–Ney validation bits/byte by order: 2: 3.7491, 3: 3.1053, 4: 2.6586, 5: 2.3879, 6: 2.2706, 7: 2.2341. The best order is at the top of the range (capped at 7) and may improve further.
