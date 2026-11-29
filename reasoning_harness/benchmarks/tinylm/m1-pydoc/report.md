# tinylm M1 (pydoc): held-out bits per character

Status: **NOT READY**.

Split by whole pydoc topic (seed 0): train 332,040, validation 42,523, test 42,856 characters; topic names in `split.json`. Lower is better. All models trained on the train split only.

**The split leaks by construction.** Pydoc topics repeat passages: 44.5% of test 32-character sequences (and 43.3% of 64-character ones) also occur in training, and high-order n-grams can copy them. The *novel* column scores only the 55.5% of test characters where the 32-character window ending at (and including) that character never occurs in training.

| Model | Parameters | Validation bpc | Test bpc | Test bpc, novel text |
|---|---:|---:|---:|---:|
| Uniform over 29 characters | — | 4.858 | 4.858 | 4.858 |
| Unigram (add-one) | — | 4.168 | 4.147 | 4.152 |
| Kneser–Ney 16-gram (order 2–16 chosen on validation) | — | 1.033 | 0.957 | 1.476 |
| T0 untrained | 345,725 | 5.350 | 5.329 | 5.329 |
| Ablation (no context), video recipe, seed 0 | 5,597 | 3.407 | 3.407 | 3.397 |
| T0, video recipe (2,001 steps), 3 seeds | 345,725 | 1.648 (1.631–1.665) | 1.601 (1.580–1.614) | 1.656 (1.641–1.676) |
| T0, 20,010 steps, seed 0 | 345,725 | 1.528 | 1.432 | 1.879 |

- All held-out characters: the video-recipe transformer **loses to** the best n-gram (1.601 vs 0.957); trained 20,010 steps, it **loses to** it (1.432).
- Novel characters only: the video-recipe transformer **loses to** the best n-gram (1.656 vs 1.476); trained 20,010 steps, it **loses to** it (1.879).

Kneser–Ney validation bpc by order: 2: 3.3958, 3: 2.5349, 4: 1.8316, 5: 1.5137, 6: 1.3821, 7: 1.31, 8: 1.2566, 9: 1.2046, 10: 1.1597, 11: 1.1255, 12: 1.0968, 13: 1.0755, 14: 1.0564, 15: 1.0431, 16: 1.033. The best order is the top of the searched range and was still improving, so a higher-order n-gram may do better still; that only strengthens the n-gram result.
Real words at t 0.8 with a train-only vocabulary: video recipe [85, 73, 84], longer training [83].
