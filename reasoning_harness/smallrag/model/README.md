# SmallRAG

Ask a factual question about English text on your own CPU. SmallRAG retrieves overlapping passages and returns a short answer copied from one passage, together with the source, evidence text and character offsets. A low score produces an explicit no-answer result. All inference runs locally.

## Try it

From the reasoning_harness directory, install the optional runtime and ask a question.

~~~sh
python -m pip install -e ".[rag]"
python -m smallrag --text "The observatory opens at nine in the morning. Its telescope was built in Lisbon." --question "Where was the telescope built?"
~~~

The answer is **Lisbon** at character offsets **73–79** (zero-based, end exclusive). Asking how much a ticket costs on the same input returns an empty answer with an explanation. To search across your own UTF-8 files, pass their paths together.

~~~sh
smallrag --file handbook.txt release-notes.md --question "When does registration close?"
~~~

The CLI reads the files as plain text. To ask about a PDF, extract its text first with docparse. SmallRAG handles short factual answers found in a single passage. Summaries, cross-document reasoning, paraphrased answers and long lists are outside this version's scope. Token overlap can miss paraphrases, and even a verbatim answer can come from the wrong passage. Inspect the returned evidence.

## Size and provenance

| Shipped asset | Bytes |
|---|---:|
| INT8 ONNX reader | 33,992,642 |
| WordPiece tokenizer | 711,396 |
| **Total inference assets** | **34,704,038** |

The size is decimal MB on disk. Python, ONNX Runtime, dependencies, user documents and runtime RAM are separate. The runtime reads the bundled files directly. The reader derives from deepset's English MiniLM-L12-H384 SQuAD 2.0 checkpoint, using lquint's ONNX export. This project applies ONNX Runtime dynamic per-channel INT8 quantization to that export and adds retrieval, answer selection and evidence attribution. [Original model](https://huggingface.co/deepset/minilm-uncased-squad2) · [Pinned source export](https://huggingface.co/lquint/minilm-uncased-squad2-onnx/tree/a7e7389ca93a51306b1410426768e79874da1551) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

PyBot's arbiter selects among candidate responses and provides a fallback. Here the candidates are text spans. BM25 ranks windows of up to 192 wordpieces with 40 wordpieces of overlap. The reader examines the best four, scoring spans up to 32 wordpieces against each window's no-answer score. The winning span must clear a margin of 7. The margin is a difference of logits. [PyBot arbiter](https://github.com/huggingface/pybot/blob/main/bot/modules/arbiter.py)

## Evaluation

We compared reading one and four retrieved passages, tuning the abstention margin on 80 SQuAD 2.0 development questions. We then evaluated on 160 questions from separate articles in the same development set. Each run supplied the reference paragraph alongside up to seven distractors from the same article, in shuffled order. Half the questions in each sample were labeled unanswerable for their original paragraph. Adding distractors can occasionally change what is answerable.

| Configuration | Exact match | Token F1 | Correct abstentions |
|---|---:|---:|---:|
| Best retrieved passage, margin 3 | 73.75% | 76.82% | 69 / 80 |
| Four retrieved passages, margin 7 | 75.00% | 77.32% | 71 / 80 |

The four-passage system exactly answered 49 of the 80 answerable questions. The other 71 exact matches came from abstentions. These are small-sample English QA results on the reader's original benchmark domain. Evaluate on questions from your own documents before relying on the answers. [Benchmark report, graphs and confusion matrices](../../benchmarks/smallrag/README.md) · [Metrics](../../benchmarks/smallrag/report.json) · [Evaluation script](../../benchmarks/smallrag/evaluate.py) · [SQuAD 2.0 dev set](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)

To reproduce the comparison, download the development JSON and run:

~~~sh
python benchmarks/smallrag/evaluate.py dev-v2.0.json
~~~
