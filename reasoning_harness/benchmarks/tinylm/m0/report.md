# tinylm M0: reproduce the video

Status: **NOT READY** (M0 is a reproduction; it says nothing about held-out quality — see M1).

Seeds: 0, 1, 2. Steps: 2001. Loss is training cross-entropy in nats per character, as the video reports it.

| | This repo | Video |
|---|---|---|
| Corpus characters | 417,421 (Python 3.12.13) | 454,780 (Python 3.13) |
| Tokens | 29 | 29 |
| Parameters, model / ablation | 345,725 / 5,597 | 345,725 / 5,597 |
| Training loss, model (mean of last 100 steps; range over seeds) | 1.1517 (1.1421–1.1673) | 1.15 (one batch) |
| Training loss, ablation | 2.3774 (2.3716–2.3815) | 2.36 (one batch) |
| Real words, untrained (t 0.8) | 1% | 1% |
| Real words, model t 0.8 | 76% (74–77) | 89% |
| Real words, ablation t 0.8 | 6% (5–7) | 9% |
| Real words, model t 0.2 | 98% (distinct 4-grams 0.47) | 99% |
| Real words, model t 2.0 | 11% (distinct 4-grams 0.98) | 10% |
| Training time per run (see note) | 179 s on 4 threads | 68 s on a 2-core CPU |

The video's real-words figures each come from **one** 396-character page. Over 50 pages per model (seeds 0-49, temperature 0.8), the spread is:

| Run | Mean | 5th pct | Median | 95th pct | Max |
|---|---:|---:|---:|---:|---:|
| t0-seed0 | 80.9% | 70% | 80% | 91% | 97% |
| t0-seed1 | 80.3% | 71% | 80% | 89% | 93% |
| t0-seed2 | 80.2% | 68% | 81% | 88% | 92% |
| ablation-seed0 | 7.7% | 4% | 8% | 12% | 15% |
| ablation-seed1 | 7.5% | 4% | 7% | 10% | 13% |
| ablation-seed2 | 8.0% | 4% | 8% | 12% | 13% |

So the video's 89% (model) and 9% (ablation) sit inside this repo's single-page spread; the gap in the table above (one page, seed 7) is sampling noise, not a failed reproduction.

Sample pages (seed 7, prompt "the ", model seed 0):

- t 0.2: `the instances of the class instances of the string of the string operations that comparisons  the builtin functions the `
- t 0.8: `the next is instance attributes will cause in this is a struct the classgetitem, floor must be calls be radegetited name`
- t 2.0: `the nextencates,nms, futud vely, lee mivsrsilj if z upor truib fboou d agaionan,und onlywwy belongbstes, alll when musto`
- untrained: `the ndxreixaoqqonmsd rsjcdav xjowlyelvdhtrgilj dfvz uz,pvt,udfsfvcgx g rgiicgrs,gfcgrccs.vjyd.zrntbstjhxrzfvgjwpdeuaggiu`

**Timing note:** The recorded 179 s per run was measured under unknown other load. Re-timed on an idle machine (2026-11-29, Intel i7-14700HX, one T0 run of 2,001 steps): 44.1 s on 4 threads, 49.6 s on 8 threads.
