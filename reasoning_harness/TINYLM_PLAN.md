# tinylm plan: a ladder of small character language models

Status: **M0 done, M1 done on pydoc, PubText code built (no data downloaded yet).** Model status: NOT READY.

## Progress (2026-11-29)

- **Built:** the `tinylm/` package. It has a model, Kneser–Ney n-gram baselines, resumable training, scoring, a CLI, and a corpus builder
  that reads only local files. It comes with 14 tests (`tests/test_tinylm*.py`). The tests include an exact parameter count, causality, n-gram
  normalisation, a sliding-window scorer checked against brute force, and resume equality.
- **M0** ([report](benchmarks/tinylm/m0/report.md)): the reproduction holds.
  - Parameters match exactly (345,725 / 5,597).
  - Training loss is 1.152 (1.142–1.167 over 3 seeds), against the video's 1.15. The ablation's loss is 2.377, against 2.36.
  - Real words at temperature 0.8 averages 80% over 50 pages. Its 95th percentile reaches 89–91%, so the video's single-page 89% is
    within normal sampling spread.
- **M1 on pydoc** ([report](benchmarks/tinylm/m1-pydoc/report.md)): **the n-gram wins**.
  - Pydoc topics repeat passages: 44.5% of test 32-character sequences also occur in training.
  - On all held-out text, Kneser–Ney (order 16) scores 0.957 bpc, against 1.601 for T0 trained with the video's recipe.
  - On novel text only, Kneser–Ney scores 1.476 against T0's 1.656.
  - Training T0 for 20,010 steps (about 92 passes over the data) lowered its training loss to 0.72 nats. But its novel-text
    score got *worse*, 1.879, because it memorised the corpus.
  - Conclusion: pydoc is too small and too repetitive to train or judge these models. The ladder needs PubText.
- **Timing:** M0's recorded 179 s per run was measured under unknown other load. Re-timed on an idle machine
  (i7-14700HX), the video recipe takes 44 s on 4 threads and 50 s on 8; more threads don't help a model this small.
  The 20,010-step run took 430 s on 8 threads, about 21 ms per step.
- **Kneser–Ney order:** its best order, 16, is the top of the searched range and was still improving, so the n-gram's
  lead on pydoc is if anything understated.
- **PubText v1 built** ([facts](benchmarks/tinylm/pubtext-v1.md)). It combines the Python 3.12 docs with one English Gutenberg shard:
  - 279 M training characters, plus 15.8 M each for validation and test.
  - 724 distinct books and 499 docs pages.
  - 0.3% of test passages occur in training.
  - Per-book copyright filtering is still to do before any weights are released.
- **M1 on PubText** ([report](benchmarks/tinylm/m1-pubtext/report.md)): **the n-gram still wins, by much less.**
  - Every model trains on the same 7 M-byte prefix and is scored on 200 seeded 5,000-byte chunks per held-out split.
  - Test bits per byte: Kneser–Ney 7-gram 2.236, against byte-level T0 (389,536 parameters, one pass, 3 seeds) at 2.457
    (2.451–2.462). Unigram is 4.585 and the untrained model 8.479.
  - The gap shrank from 0.64 bits on pydoc to 0.22, on text with no meaningful train/test overlap.
  - Fit check: on chunks of its own training prefix T0 scores 2.228 bits per byte, 0.23 better than held-out. That gap
    mixes memorising with the training books differing from the held-out books. The two held-out splits differ by 0.11
    from each other for that reason alone, so this data doesn't say whether T0 is overfitting, under-trained or too small.
    M2 (more data per rung, larger models) tests that.
  - The n-gram was built in NumPy (`tinylm/ngram_np.py`, orders up to 7) and is tested position by position against the dict-based
    reference. Its gains are flattening: 6-gram 2.383, 7-gram 2.366 on validation.
- **M2, rung T1** ([report](benchmarks/tinylm/m2-t1/report.md)): a 2×2 of model size against amount of data, on M1's exact
  held-out chunks (checksums verified). Test bits per byte, about one pass over each prefix:
  - Kneser–Ney: 2.236 on 7 MB, 2.102 on 20 MB.
  - T0 (389,536 parameters): 2.457 on 7 MB, 2.272 on 20 MB.
  - T1 (875,264 parameters, context 128, 3 seeds): 2.189 (2.184–2.194) on 20 MB.
  - More data helped T0 by 0.184 bits; the bigger model added 0.083 on the same data.
  - **The n-gram still wins, but the gap keeps closing:** 0.64 bits on pydoc, 0.22 in M1, 0.087 now.
  - T0's own-text advantage shrank from 0.23 to 0.14 bits with more data. T1's is 0.145.
  - T1 training took 1,050 s for seed 0. Seeds 1 and 2 took 23,284 s and 4,256 s, most likely because the laptop slept or throttled.
- **M3, mixing T1 with the n-gram** ([report](benchmarks/tinylm/m3-mix/report.md)): **the mixture beats the n-gram.**
  - Nothing was retrained. The bytes are mixed as p = λ·p_T1 + (1−λ)·p_n-gram.
  - λ was fitted on validation (0.42–0.43), and test was scored once, on M2's exact chunks. Both models reproduced their M2 scores first.
  - Test bits per byte: 1.9844, 1.9870 and 1.9841 for the 3 T1 seeds, against 2.1023 for the n-gram. That's 0.115–0.118 better,
    and every paired-bootstrap 95% interval is below zero.
  - Variant B, with λ per n-gram context-count bucket, adds only about 0.001. λ leans towards the n-gram where it has seen the
    context 16–63 times (0.33), and evens out where it has seen it rarely (about 0.5).
  - Cost: the mixture needs the n-gram's 6.3 M table entries (173 MB in memory) beside T1's 3.5 MB.
- **Next: M2, rung T2** (~3 M parameters, ~60 M bytes).
  - Given T1, push data harder than size.
  - Consider a learning-rate schedule only as a separate, labelled experiment, so rungs stay comparable.
  - Original line: T1 (~1 M parameters, ~20 M bytes) and T2 (~3 M, ~60 M bytes), 3 seeds each, on the same held-out chunks.
  - At about 21 ms per step for T0, T1 and T2 will take minutes to roughly an hour per seed on this machine. Measure T1 first.
  - Re-fit the n-gram on each rung's prefix, so every rung is compared with an n-gram on the same data.
  - RAM is a constraint: about 4.8 GB was free. A 60 M-byte prefix makes each uint64 code array about 480 MB, and
    `np.unique` needs temporaries on top, so fit the n-gram one order at a time and never while a training run is going. Started from the Short "Let's Build a Tiny LLM Together — From
Scratch in Python | Let's Build It #10" by Runtime Explained, and its MIT-licensed source,
[waleedmousa/lets-build-it/tiny-llm](https://github.com/waleedmousa/lets-build-it/tree/main/tiny-llm).
The video's captions were not retrievable and its frames were only partly captured, so every fact below comes
from the video's title and description and from the source code, not from a full viewing.

## What the video builds (facts from its code)

| | Their full model (`tiny_llm.py`) | Their ablation (`step5_simple_model.py`) |
|---|---|---|
| Corpus | Python's built-in pydoc topics (`pydoc_data.topics`), lowercased, whitespace collapsed, filtered to `a–z`, space, `.` and `,`: **454,780 characters, 29 tokens** | same |
| Model | Learned token + position embeddings, `nn.TransformerEncoder` with a causal mask: 3 pre-norm layers, width 96, 4 heads, FFN 384, dropout 0, context 48 | Embedding → linear: sees only the current character |
| Parameters | 345,725 | 5,597 |
| Training | AdamW, lr 3e-3, batch 32 random windows, 2,001 steps (≈3.07 M character positions, ≈6.8 passes over the corpus), seed 0, CPU | same |
| Final loss | 1.15 nats/char (**training batch**; ≈1.66 bits/char) | 2.36 nats/char |
| Generation | Temperature sampling (0.8 default), no top-k/top-p | same |

Their headline numbers (1%, 89%, 9%, 99%, 10%) come from one recorded run. They are scores on a
"real words" metric: the share of generated letters in words of two or more letters that occur
anywhere in the training text. Before training the score was 1%; trained at temperature 0.8 it was
89%; the no-context ablation got 9%; temperature 0.2 got 99% but produced repetitive text; and
temperature 2.0 got 10%. Their README doesn't name the model behind the two temperature runs; it is presumably the full model.

What their setup does **not** measure, and the video says so itself:
- There is no validation split. All windows are drawn from the same 455k characters, so the
  1.15 loss is a training loss.
- "Real words" rewards copying. The repetitive 99% run proves it can be gamed. It is not a measure of language
  modelling quality.
- There are no baselines. A simple character n-gram model would likely beat 0.35 M parameters on this much
  data. That needs measuring, not assuming.

## Prior art in this repo

The earlier sys2 autoregressive decoder failed: 0% greedy success on 4×4 mazes, NLL 3.43, and no gain from feedback
([benchmarks/README.md](benchmarks/README.md)). That model was asked to *solve a task* by generating
text. tinylm asks only for next-character prediction on natural text. That objective is well posed, and held-out
bits per character score it directly. We keep sys2's discipline:
- an untrained control;
- saved evidence before every gate;
- fresh run directories;
- resumable checkpoints;
- **NOT READY** until the gates pass.

## Principles

1. **Measure on held-out text.** Split by whole document (whole pydoc topic, whole book or whole article), never by
   random windows, so the evaluation text never overlaps the training text. **enwik8 is the one exception.** It uses
   its standard split (the first 90 M bytes for training, the next 5 M for validation, the last 5 M for test) and byte-level tokens, so its
   bpc can be compared with published results.
2. **Primary metric: held-out bits per character (bpc).** Secondary metrics: the video's "real words" score (only
   at temperature 0.8, next to a diversity measure such as distinct 4-grams), and sample pages.
3. **Honest bars.** Compare every model against an untrained model, a unigram model, and a smoothed character
   n-gram model (Kneser–Ney, order 3–7, picked on validation data). The n-gram plays the role BFS plays for
   sys2: if a transformer does not beat it, say so.
4. **Fit the data to the model size.** 455k characters is already small for 0.35 M parameters. Larger models get
   more data, not just more training passes. Report characters seen per parameter for every run.
5. **CPU first, and measure everything.** The machine has 28 cores, torch 2.8 (CPU build) and no validated
   GPU. Training times are measured, not taken from the video's 68 s on 2 cores.
6. **Permissive data only.** Check every corpus licence before download, and record it in the run
   manifest.

## Layout

- A new `tinylm/` package next to `sys2/`, `arena/` and `docparse/`.
- `pyproject.toml`: add a `tinylm = "tinylm.cli:main"` script and add `tinylm*` to the package
  include list.
- Modules:
  - `data.py`: corpus builders, document-level split, tokenizer;
  - `model.py`: a configurable causal transformer, plus the no-context ablation;
  - `ngram.py`: the baselines;
  - `train.py`: resumable training, sys2-style;
  - `bench.py`: bpc, real words, diversity and samples;
  - `cli.py`: the train, generate and bench commands.
- Evidence goes in `benchmarks/tinylm/<run>/` (report.md and report.json, configs, logs, samples).
  Weights stay out of git, as with sys2 and depth 5.
- Tests go in `tests/test_tinylm.py`, covering:
  - causal masking (changing a future character never changes past logits);
  - resume equals an uninterrupted run;
  - bpc matches a hand-computed value on a fixed toy corpus;
  - no document appears in both train and eval;
  - generation is deterministic for a fixed seed.

## The size ladder

**Decision (2026-11-29): every rung trains on public text, not only the Python manual.** The pydoc
topics are used only for the M0 reproduction. After that, all rungs draw from one public corpus and are
scored on one fixed held-out set, so bpc is comparable from rung to rung.

**The public corpus** ("PubText") is a mix, with each source's licence checked and recorded before download:
- Project Gutenberg books that are public domain in the US. Strip the Gutenberg headers and licence footers, and record each book's ID.
- The CPython documentation text (PSF licence).
- Wikipedia text via enwik8 (CC BY-SA / GFDL), kept as its own track (see below).

Rules for the mix:
- **Split:** by whole book or whole docs page, fixed once with a seed and saved as a manifest. Train, validation and test are 90 / 5 / 5 by characters.
- **Sizing:** each rung uses a prefix of the same shuffled training documents, sized to the rung's characters-per-parameter target. The validation and test sets never change.
- **Tokens:** byte-level, so case, digits and punctuation are kept. The video's 29-character filter is used only for M0.

| Rung | Approx. params | Shape (to tune) | Training text | Purpose |
|---|---:|---|---|---|
| T0 | 0.35 M | Their exact model: 3 layers, width 96, context 48 | M0: pydoc topics (29 tokens). Then: ~7 M chars of PubText (bytes) | Reproduce their run, then the same size on public text |
| T1 | ~1 M | 4 layers, width 128, context 128 | ~20 M chars of PubText | First gain from context length and width |
| T2 | ~3 M | 6 layers, width 192, context 256 | ~60 M chars of PubText | Should clearly beat the n-gram baseline |
| T3 | ~10 M | 8 layers, width 320, context 256 | ~200 M chars of PubText; plus a separate enwik8 run on its standard split | Largest rung; the enwik8 run compares with published bpc |

These sizes follow the same rough figure of about 20 characters per parameter. They are a starting point to check at M1, not a
rule. Gutenberg alone exceeds 200 M characters, so no rung needs to repeat data.

- **Vocabulary.** Each rung keeps a character vocabulary (fixed per corpus). A byte-level vocabulary is an option at T2+ for
  case and punctuation.
- **Compute.** The cost is roughly 6 × params × characters seen in FLOPs. For example, T3 at about 200 M characters is about 1.2 × 10¹⁶ FLOPs.
  Wall-clock time on this machine is to be measured at T0/T1 and then extrapolated, not assumed.

## Optional: put the ladder to work in docparse

docparse's OCR model reads text from pixels. A small character model could rescore OCR alternatives,
if the OCR decoder exposes per-position candidates or beam hypotheses (to verify in `docparse/ocr/`). Success would be a
measurable drop in character error rate (CER) on docparse's existing benchmarks, at a given CPU cost, for each rung.
That would give the size ladder a practical result. It stays optional until the core gates pass.

## Milestones and gates

| Milestone | Contents | Gate |
|---|---|---|
| M0 Reproduce | T0 with their settings on the `pydoc_data` that ships with this repo's venv, three seeds. Python 3.12.13 here gives **417,421 characters, 29 tokens** with their cleaning, about 8% less than their 454,780 from Python 3.13, so exact numbers will differ. | Mean training loss over the last 100 steps, averaged across seeds, close to their single-batch 1.15 (report the spread). Real words at temperature 0.8 near their 89%. Ablation near 2.36 / 9%. The actual corpus size is recorded in the run manifest. |
| M1 PubText + honest baseline | Build PubText with a licence manifest and frozen splits. Untrained, unigram, n-gram (orders 3–7) and T0 on PubText, all on held-out bpc. Also re-score the video's pydoc model on a held-out pydoc split. | Report all numbers whatever they show. T0 is only called useful if it beats the best n-gram on held-out bpc. |
| M2 Ladder | T1 and T2 on PubText, with three seeds each | Each rung improves held-out bpc over the previous rung and over the n-gram, with seed spread reported. Characters seen per parameter recorded. |
| M3 Ablations | No-context model, context length sweep, temperature sweep (0.2 / 0.8 / 2.0) with diversity reported next to real words | The real-words-versus-diversity trade-off is documented; the 99%-at-0.2 effect is reproduced and explained |
| M4 T3 + card | T3 on PubText, plus the separate enwik8 run (if the licence check passes); `TINYLM.md` model card in the repo's format; README link | Held-out bpc on enwik8 reported against published small-model results, with their parameter counts. NOT READY is removed only when M1–M3 gates pass. |
| (M5 optional) | docparse rescoring | Lower CER on docparse benchmarks with a latency budget per page |

## Decisions

- **Data (decided 2026-11-29):** public text on all rungs, as described under the size ladder.

## Open decisions

- **The model's purpose.** General public text points to a general small language model. Whether to pursue the
  docparse OCR rescoring (M5) is still open. OCR text is mostly English prose and documents, so PubText suits it.
- **Licences.** Results on enwik8 are widely published, but its licence (CC BY-SA / GFDL) must be confirmed before any
  weights are released.
