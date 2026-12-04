# ML-AI

Six projects cover document parsing, puzzle solving, chess, maze planning, language modeling and question answering. Try three in your browser or use the shared Python workflow to train, evaluate and export a model locally.

## Model index

| Project and guide | Try it | Weights | See a result |
|---|---|---|---|
| [docparse](reasoning_harness/DOCPARSE.md) · Document parsing and OCR | [Upload a PDF](https://huggingface.co/spaces/Kedhareswer/docparse) and select a block in **Pages** to inspect its text. | [OCR model](https://huggingface.co/Kedhareswer/docparse) | [Parsing benchmark](reasoning_harness/evidence/docparse/parsebench_dimensions.png) |
| [Puzzle Arena](reasoning_harness/ARENA.md) · Puzzle-solving networks | [Open Sudoku](https://huggingface.co/spaces/Kedhareswer/puzzle-arena) and compare the network alone with backtracking on the same board. | [Puzzle models](https://huggingface.co/Kedhareswer/puzzle-arena) | [Watch a solve](reasoning_harness/evidence/arena/arena-demo.mp4) |
| [depth 5](reasoning_harness/DEPTH5.md) · CPU chess engine | [Play the engine](https://kedhareswer-puzzle-arena.hf.space/depth5). Make the first move and watch its reply. | [NNUE model](https://huggingface.co/Kedhareswer/depth-5) | [Chess puzzle benchmark](reasoning_harness/evidence/chess_nnue/kagi_puzzles.png) |
| [Tiny System 2](reasoning_harness/MODEL_CARD.md) · Maze-planning policy | [Launch the local maze UI](reasoning_harness/SYS2.md#run-the-packaged-model) and change a wall to test a new route. | [Packaged policy](reasoning_harness/artifacts/policy-v1/) | [Watch the maze replay](reasoning_harness/evidence/solving-demo.mp4) |
| [SmallRAG](reasoning_harness/smallrag/model/README.md) · Local English document QA | [Ask a question about your text](reasoning_harness/smallrag/model/README.md#try-it) and inspect the cited passage. | [34.70 MB reader and tokenizer](reasoning_harness/smallrag/model/) | [QA benchmarks and confusion matrices](reasoning_harness/benchmarks/smallrag/README.md) |
| [tinylm](reasoning_harness/TINYLM_PLAN.md) · Experimental character and byte language models | [Train and sample locally](reasoning_harness/README.md#run-the-workflow) using Python documentation as the corpus. | No released weights | [Held-out language-model results](reasoning_harness/benchmarks/tinylm/m3-mix/report.md) |

The three browser demos run on two Hugging Face Spaces. docparse has its own Space. Puzzle Arena also hosts the depth 5 chessboard.

### Demo previews

| docparse · parsing results | Puzzle Arena · verified Sudoku | depth 5 · chess puzzle results |
|---|---|---|
| [![docparse benchmark scores by document parsing task](reasoning_harness/evidence/docparse/parsebench_dimensions.png)](https://huggingface.co/spaces/Kedhareswer/docparse) | [![Sudoku board with a verified solution](reasoning_harness/evidence/arena/sudoku-search.png)](https://huggingface.co/spaces/Kedhareswer/puzzle-arena) | [![depth 5 performance on Kagi chess puzzles](reasoning_harness/evidence/chess_nnue/kagi_puzzles.png)](https://kedhareswer-puzzle-arena.hf.space/depth5) |

[Run the training workflow](reasoning_harness/README.md#run-the-workflow) · [Browse archived coursework and datasets](archive/)
