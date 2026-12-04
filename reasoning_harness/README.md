# Small model workflows

Train and evaluate five small models from scratch, or ask questions about your documents with a sixth project, SmallRAG, which uses a quantized pretrained reader.

## Model index

| Project and guide | Try it | Weights | See a result |
|---|---|---|---|
| [docparse](DOCPARSE.md) · Document parsing and OCR | [Upload a PDF](https://huggingface.co/spaces/Kedhareswer/docparse) and select a block in **Pages** to inspect its text. | [OCR model](https://huggingface.co/Kedhareswer/docparse) | [Parsing benchmark](evidence/docparse/parsebench_dimensions.png) |
| [Puzzle Arena](ARENA.md) · Puzzle-solving networks | [Open Sudoku](https://huggingface.co/spaces/Kedhareswer/puzzle-arena) and compare the network alone with backtracking on the same board. | [Puzzle models](https://huggingface.co/Kedhareswer/puzzle-arena) | [Watch a solve](evidence/arena/arena-demo.mp4) |
| [depth 5](DEPTH5.md) · CPU chess engine | [Play the engine](https://kedhareswer-puzzle-arena.hf.space/depth5). Make the first move and watch its reply. | [NNUE model](https://huggingface.co/Kedhareswer/depth-5) | [Chess puzzle benchmark](evidence/chess_nnue/kagi_puzzles.png) |
| [Tiny System 2](MODEL_CARD.md) · Maze-planning policy | [Launch the local maze UI](SYS2.md#run-the-packaged-model) and change a wall to test a new route. | [Packaged policy](artifacts/policy-v1/) | [Watch the maze replay](evidence/solving-demo.mp4) |
| [SmallRAG](smallrag/model/README.md) · Local English document QA | [Ask a question about your text](smallrag/model/README.md#try-it) and inspect the cited passage. | [34.70 MB reader and tokenizer](smallrag/model/) | [QA benchmarks and confusion matrices](benchmarks/smallrag/README.md) |
| [tinylm](TINYLM_PLAN.md) · Experimental character and byte language models | [Train and sample locally](README.md#run-the-workflow) using Python documentation as the corpus. | No released weights | [Held-out language-model results](benchmarks/tinylm/m3-mix/report.md) |

The three browser demos run on two Hugging Face Spaces. docparse has its own Space. Puzzle Arena also hosts the depth 5 chessboard.

### Demo previews

| docparse · parsing results | Puzzle Arena · verified Sudoku | depth 5 · chess puzzle results |
|---|---|---|
| [![docparse benchmark scores by document parsing task](evidence/docparse/parsebench_dimensions.png)](https://huggingface.co/spaces/Kedhareswer/docparse) | [![Sudoku board with a verified solution](evidence/arena/sudoku-search.png)](https://huggingface.co/spaces/Kedhareswer/puzzle-arena) | [![depth 5 performance on Kagi chess puzzles](evidence/chess_nnue/kagi_puzzles.png)](https://kedhareswer-puzzle-arena.hf.space/depth5) |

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
