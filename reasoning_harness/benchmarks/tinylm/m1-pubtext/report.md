# tinylm M1 (PubText v1): held-out bits per byte

Status: **NOT READY**.

Every model trains on the same 7,000,000-byte prefix of the shuffled PubText training documents (sha256 `46d0ee78b5f9…`) and is scored on 200 seeded 5,000-byte chunks per held-out split (999,800 scored bytes; offsets and checksums in `eval_chunks.json`). Each chunk is scored on its own, so history never crosses chunks. T0 at byte level: context 48, 18.0 bytes seen per parameter, 1.0 passes over the prefix. Lower is better.

| Model | Parameters | Validation bits/byte | Test bits/byte | Test bits/char |
|---|---:|---:|---:|---:|
| Uniform over 256 bytes | — | 8.000 | 8.000 | 8.033 |
| Unigram (add-one) | — | 4.695 | 4.585 | 4.603 |
| Kneser–Ney 7-gram (order 2–7 chosen on validation) | — | 2.365 | 2.236 | 2.245 |
| T0 untrained | 389,536 | 8.498 | 8.479 | 8.514 |
| T0, 4,560 steps, 3 seeds | 389,536 | 2.566 (2.554–2.573) | 2.457 (2.451–2.462) | 2.467 (2.461–2.472) |

T0 **loses to** the best n-gram on held-out PubText: 2.457 vs 2.236 bits per byte.

Fit check: scored the same way on 200 seeded chunks of its own training prefix, T0 gets 2.228 bits per byte (2.224–2.232), 0.229 better than on held-out test text. That gap mixes two things this data cannot separate: memorising the training text, and the training books simply differing from the held-out books (names, topics, style). For scale, the two held-out splits differ by 0.109 from each other because they contain different books. Whether more data or a larger model closes the gap to the n-gram is what M2 tests.

Kneser–Ney validation bits/byte by order: 2: 3.77, 3: 3.1474, 4: 2.7245, 5: 2.4779, 6: 2.3825, 7: 2.3655. The best order is the top of the searched range (capped at 7 by the uint64 encoding) and was still improving, so a higher order may do better.

Sample pages (prompt "The ", temperature 0.8, page seed 7). Real words here is the video's score computed after lowercasing both the sample and the training vocabulary.

- seed 0 (distinct 4-grams 0.88, real words 78%): `The Two vessel. By which a curious more of view their was sayself face of a signituation of disiteroctly and navigation instantly pieces, and Sleathwardwing ⏎ h`
- seed 1 (distinct 4-grams 0.901, real words 74%): `The clothes were never gone brought through ⏎ induscasion of all I call to already that was wonder the barker and approaching skell pinjure and Sleeples, with ⏎`
- seed 2 (distinct 4-grams 0.855, real words 71%): `The class and charge in feell quaint of the ⏎ induccliar assually the comminate of the two direction of her health part and slanks ppeached hiron began? Adm. ⏎ `
