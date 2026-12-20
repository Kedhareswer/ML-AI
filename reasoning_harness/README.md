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

Each invocation needs a fresh `--run` directory. Training writes to `model/` and evaluation writes to `eval/`. Use the project's own CLI for checkpoint resume where supported.

### Compare and export candidates

```sh
model-workflow tinylm --run runs/lm-next --steps 3 --characters 128 --baseline runs/lm-smoke --target 5 --max-mb 300
model-workflow list
```

Each evaluated run has a `workflow.json` registry entry with the run name, architecture, arguments, file hashes, benchmark identity, score and export decision. The directory tree is the registry. Keep the model manifest and evaluation report alongside the entry. From this directory, `list` shows packaged assets with their recorded scores and sizes in bytes, followed by workflow runs. Use `list --root runs` to show just those runs.

The default size gate checks the inference assets and final ZIP against 300,000,000 bytes. Use `--max-mb` to set a different cap, up to 1000 for larger models such as a SmallRAG reader. Training checkpoints, runtime libraries and inference RAM are separate. A rejected run exits nonzero and retains its diagnostics. Only passing runs get `export.zip`.

Set `--target` to require a minimum success fraction from 0 to 1, or a **maximum** bits per character for TinyLM. `--baseline` requires an accepted run of the same project with matching evaluation cases and blocks regressions. Ties pass. Both options are optional so smoke runs can exercise packaging. Acceptance describes the requested checks. See each project's benchmark report for its full readiness criteria.

| Project | Gate metric | Diagnostics under eval/ |
|---|---|---|
| sys2 | Greedy solve rate | Failed maze records in `failures.jsonl` |
| arena | Neural solve rate without backtracking | Failed puzzle records in `failures.jsonl` |
| depth5 | Combined test and daily solve rate | Puzzle IDs in `failures_nnue_full.jsonl` |
| docparse | Exact degraded lines on held-out fonts | Incorrect predictions in `failures.jsonl` |
| tinylm | Test bits per character | Up to 50 highest-loss positions in `failures.jsonl` |
| grad | Exact answer match after trimming whitespace | Missed chats and predictions in `failures.jsonl` |

### Retrain Arena on hard examples

After generating Queens data as described below, use the packaged network to find mistakes on the training split. The workflow checks clue overlap with the held-out data and verifies the supplied solutions. Each missed training puzzle appears once more in `retrain.jsonl` and is recorded in `corrections.jsonl`. Arena trains a fresh candidate, or with `--warm-start` fine-tunes the mining network itself. Pair `--warm-start` with a lower `--lr`, such as `3e-4`. With `--mine-from`, export requires a higher score than the mining network on the same evaluation puzzles, and the gain must pass an exact McNemar test on the puzzles only one of them solves. `--alpha` sets the significance level, 0.05 by default, and `workflow.json` records the wins, losses and p-value. Training uses CUDA when it is available. Reserve a separate final test set for reporting after repeated tuning.

```sh
model-workflow arena --run runs/queens-next --data data/queens/train.jsonl --test data/queens/test.jsonl --mine-from artifacts/arena/queens
```

### Fine-tune a chat model with Grad

Install the [Grad CLI](https://github.com/Kedhareswer/grad#train-locally) on Linux or macOS. The workflow calls `grad train --local` with the SFT recipe. On Windows run the workflow and Grad together inside Linux. Supply UTF-8 JSONL with one text conversation per line ending in a user question and assistant answer. Keep evaluation prompts separate from training. For example, put this line in `train.jsonl`.

```json
{"messages":[{"role":"user","content":"What is 2 + 3?"},{"role":"assistant","content":"5"}]}
```

Put a different example in `test.jsonl`, such as the question `What is 4 + 3?` with answer `7`. First check the CPU plan. The second command uses Grad's randomly initialized test model to exercise training, merging and local evaluation.

```sh
model-workflow grad --run runs/grad-plan --model test/tiny-qwen3 --data train.jsonl --device cpu --plan
python -m pip install transformers
model-workflow grad --run runs/grad-smoke --model test/tiny-qwen3 --data train.jsonl --test test.jsonl --device cpu --quant none
```

For real runs choose a compatible Grad catalog model, set `--epochs` and supply a task-specific `--target`. Use `--qlora` on supported CUDA devices. Grad stores its local training bundle under the run directory. The harness evaluates the complete merged export with greedy decoding up to 128 new tokens. `--quant none` uses Hugging Face weights. The default `q4_k_m` GGUF path requires `llama-cpp-python` plus llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize` on PATH. A small adapter can still produce a large merged model, so check the size of the intended base against `--max-mb` before training. A 0.8B base at 4-bit is about 400 MB, so it needs a raised cap.

## Run each project

- **Maze planning** — `model-workflow sys2 --run runs/maze`. Use `--mazes`, `--steps` and `--count` to adjust training and evaluation size.
- **Puzzle Arena** — Generate a disjoint pair with `python scripts/build_datasets.py --out data --kinds queens --workers 1`, then run `model-workflow arena --run runs/queens --data data/queens/train.jsonl --test data/queens/test.jsonl`. The shared command covers Arena's grid networks.
- **depth 5** — Install the games dependencies with `python -m pip install -e ".[games]"` and prepare the packed evaluations using the depth 5 guide. Run `model-workflow depth5 --run runs/chess --data runs/nnue/data/evals24.npz`. Evaluation uses the checkout's test and daily puzzle sets with a one-second move budget.
- **docparse** — Install `python -m pip install -e ".[docs]"` and the Linux training and held-out fonts listed in [the renderer](docparse/ocr/render.py), then run `model-workflow docparse --run runs/ocr`. PowerPoint, legacy Word and Excel, RTF, and OpenDocument conversion require LibreOffice with `soffice` on PATH.
- **tinylm** — `model-workflow tinylm --run runs/lm` uses the full test split. Use the same Python version when comparing runs because its bundled documentation supplies the corpus.
