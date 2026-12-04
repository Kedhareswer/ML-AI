# ML-AI

Five small models trained from scratch to solve puzzles, play chess, read documents, plan maze routes and predict text. You can try the released models in a browser or use the shared Python workflow to train, evaluate and export one yourself.

**[Try a Sudoku in Puzzle Arena](https://huggingface.co/spaces/Kedhareswer/puzzle-arena)**. Choose Sudoku and run the network with backtracking. Inspect the filled board and the verifier's verdict. Then try the network alone on the same puzzle. Does it still solve it?

[![Puzzle Arena showing a Sudoku-Extreme puzzle solved with network-guided backtracking and its verifier result](reasoning_harness/evidence/arena/sudoku-search.png)](https://huggingface.co/spaces/Kedhareswer/puzzle-arena)

[Watch the two-minute Arena recording](reasoning_harness/evidence/arena/arena-demo.mp4) · [Train and export your first model](reasoning_harness/README.md#run-the-workflow)

| Project | What it is | Card | Try it |
|---|---|---|---|
| **docparse** | Document parser with a 6 MB OCR model (PDF, images, Word, Excel, PowerPoint); ParseBench 36.2 | [DOCPARSE.md](reasoning_harness/DOCPARSE.md) | [Space](https://huggingface.co/spaces/Kedhareswer/docparse) · [model](https://huggingface.co/Kedhareswer/docparse) |
| **depth 5** | 4.8 MB NNUE chess engine on CPU; 2446 on the ChessBench LLM scale (best LLM 2144), 96.6% on Kagi's LLM chess puzzles | [DEPTH5.md](reasoning_harness/DEPTH5.md) | [Play](https://kedhareswer-puzzle-arena.hf.space/depth5) · [vs LLMs](https://llm-chess-agentic.vercel.app) · [model](https://huggingface.co/Kedhareswer/depth-5) · [Lichess](https://lichess.org/@/paddyoaktree) |
| **Puzzle Arena** | Networks for Sudoku, Queens, Tango, Zip, chess and more | [ARENA.md](reasoning_harness/ARENA.md) | [Space](https://huggingface.co/spaces/Kedhareswer/puzzle-arena) |
| **tinylm** | Experimental character and byte language models. In progress, no released weights. | [Milestones](reasoning_harness/TINYLM_PLAN.md) | [Benchmarks](reasoning_harness/benchmarks/tinylm/) |
| **Tiny System 2** | 32 MB maze-planning policy with verified search | [MODEL_CARD.md](reasoning_harness/MODEL_CARD.md) | — |

```bash
cd reasoning_harness
pip install -e '.[docs]'
docparse ui            # http://127.0.0.1:7862
```

For PowerPoint, legacy Office, RTF and OpenDocument conversions, install LibreOffice and put `soffice` on PATH.

[`archive/`](archive/) keeps older coursework notebooks and datasets. docparse's corpus builder
(`scripts/build_doc_corpus.py`) and real-PDF benchmark read a few files from there.
