# Small model workflows

Train one of five small models from scratch, evaluate its weights on the project's own task, and export the files needed for inference. Each project defines its own data and metrics.

**Try a trained model first.** In [Puzzle Arena](https://kedhareswer-puzzle-arena.hf.space/), open Sudoku and choose **Network + backtracking search**. Run **Network only (one pass, no backtracking)** on the same board and compare the verdicts. To try training instead, [run the local workflow](#run-the-workflow).

[![Puzzle Arena showing a verified solution to a held-out Sudoku puzzle](evidence/arena/sudoku-search.png)](https://kedhareswer-puzzle-arena.hf.space/)

The captured run explored 54 states before the verifier accepted the solution. [Watch the session](evidence/arena/arena-demo.mp4) · [Inspect the recorded response](evidence/arena/captures.json)

| Project | Training and evaluation | Guide |
|---|---|---|
| Tiny System 2 | Learn moves from generated mazes. Compare policy rollouts, verified search and BFS on unseen layouts. | [Usage](SYS2.md) · [Model card](MODEL_CARD.md) |
| Puzzle Arena | Train a grid network on one puzzle family. Measure held-out solve rates with and without search. | [Datasets and games](ARENA.md) |
| depth 5 | Train an NNUE evaluator on packed Lichess positions. Measure how often the CPU engine solves held-out chess puzzles. | [Data preparation and engine benchmarks](DEPTH5.md) |
| docparse | Train a line recognizer on rendered text. Measure OCR errors on held-out lines, synthetic pages and available real PDFs. The parser accepts PDF, images, Word, Excel and PowerPoint. | [Formats, OCR and benchmarks](DOCPARSE.md) |
| tinylm | Train a character model on Python documentation and measure bits per character on held-out topics. The broader language-model project is **in progress, with no released weights**. | [Milestones](TINYLM_PLAN.md) · [Results](benchmarks/tinylm/) |

## Run the workflow

From the checkout's `reasoning_harness` directory, use Python 3.10+ and install the package. This short CPU example uses Python's bundled documentation and one optimizer step to exercise the workflow.

```sh
python -m pip install -e .
model-workflow tinylm --run runs/lm-smoke --steps 1 --characters 128
```

Open `runs/lm-smoke/eval/report.json` for the test split, number of scored characters and bits per character (lower is better). To try the exported model, unpack the ZIP and load it with the project's inference command.

```sh
python -m zipfile -e runs/lm-smoke/export.zip runs/lm-inference
tinylm sample --run runs/lm-inference --prompt "the " --chars 80
```

Each invocation needs a new `--run` directory. Training writes to `model/`, the benchmark writes to `eval/`, and a successful evaluation produces `export.zip` with native inference weights and any required configuration. Check the benchmark report for quality gates. If a stage fails, its files remain available for diagnosis. Use the project's own CLI for checkpoint resume where supported.

## Run each project

- **Maze planning** — `model-workflow sys2 --run runs/maze`. Use `--mazes`, `--steps` and `--count` to adjust training and evaluation size.
- **Puzzle Arena** — Generate a disjoint pair with `python scripts/build_datasets.py --out data --kinds queens --workers 1`, then run `model-workflow arena --run runs/queens --data data/queens/train.jsonl --test data/queens/test.jsonl`. The shared command covers Arena's grid networks.
- **depth 5** — Install the games dependencies with `python -m pip install -e ".[games]"` and prepare the packed evaluations using the depth 5 guide. Run `model-workflow depth5 --run runs/chess --data runs/nnue/data/evals24.npz`. Evaluation uses the checkout's test and daily puzzle sets with a one-second move budget.
- **docparse** — Install `python -m pip install -e ".[docs]"` and the Linux training and held-out fonts listed in [the renderer](docparse/ocr/render.py), then run `model-workflow docparse --run runs/ocr`. PowerPoint, legacy Word and Excel, RTF, and OpenDocument conversion require LibreOffice with `soffice` on PATH.
- **tinylm** — `model-workflow tinylm --run runs/lm` uses the full test split. Use the same Python version when comparing runs because its bundled documentation supplies the corpus.
