# SmallRAG benchmark

Reading four retrieved windows found an annotated answer span for **78 of 80** answerable questions. The reader returned an exact answer for **49 of those 80**. On the other 80 questions, it correctly abstained **71 times**. The difference between finding the evidence and selecting the answer is the largest remaining source of error in this sample.

![Comparison of retrieval recall, token F1, exact match and correct abstentions](quality.png)

## Dataset and evaluation design

We used Stanford's English SQuAD 2.0 development JSON. Its questions have human-written span annotations or an unanswerable label for a particular Wikipedia paragraph. The pretrained reader was fine-tuned on SQuAD 2.0. This experiment measures performance within that domain on a sample of the public development set. [Dataset and license (CC BY-SA 4.0)](https://rajpurkar.github.io/SQuAD-explorer/) · [Download dev-v2.0.json](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json)

1. Shuffle articles with seed 440. Reserve the first 12 articles for calibration and draw evaluation questions from the remaining articles. With seed 2026, sample 40 answerable and 40 unanswerable calibration questions, then 80 of each for evaluation.
2. Give the model the original paragraph and up to seven other paragraphs from the same article in shuffled order. Score against the original annotations. A distractor can occasionally contain another valid answer. These results apply to small, related document collections.
3. Rank overlapping text windows with BM25. Compare passing the first window or the first four to the same quantized reader. For each configuration, choose the integer abstention margin from −6 through 10 with the highest calibration token F1. Ties take the lowest margin. Select the window count on calibration F1, then freeze both settings for evaluation.
4. Give each question equal weight. For exact match and token F1, lowercase, remove ASCII punctuation and English articles, normalize whitespace, and take the best score across reference answers. A correct abstention scores one on both metrics. Token F1 measures overlap of answer words. Answer-decision F1 treats any returned span as a positive decision, including a wrong span.

## Results on the 160 evaluation questions

| Metric | Top 1, margin 3 | Top 4, margin 7 |
|---|---:|---:|
| Exact match, all questions | 73.75% | 75.00% |
| Token F1, all questions | 76.82% | 77.32% |
| Exact answers on answerable questions | 49 / 80 | 49 / 80 |
| Token F1 on answerable questions | 67.38% | 65.90% |
| Retrieved an entire annotated span in its original paragraph | 67 / 80 | 78 / 80 |
| Returned a span from the original paragraph on answerable questions | 57 / 80 | 56 / 80 |
| Correct abstentions on unanswerable questions | 69 / 80 | 71 / 80 |
| Answer-decision precision / recall / F1 | 84.51 / 75.00 / 79.47% | 86.76 / 73.75 / 79.73% |
| End-to-end CPU latency, median / 95th percentile | 18.4 / 24.7 ms | 67.8 / 80.8 ms |

The two extra correct abstentions account for the entire exact-match gain. Reading four windows also increased median latency by about 3.7×. Timings cover one question at a time with two inference threads, including tokenization, retrieval and span selection. Model loading, dataset preparation and scoring are excluded. The bundled reader and tokenizer occupy 34,704,038 bytes on disk.

## Answerability confusion matrices

![Counts for the top-one and top-four answer-or-abstain decisions](confusion.png)

| Reference label | Top 1 answered | Top 1 abstained | Top 4 answered | Top 4 abstained |
|---|---:|---:|---:|---:|
| Answerable | 60 | 20 | 59 | 21 |
| Unanswerable | 11 | 69 | 9 | 71 |

Of the 59 answers returned on answerable questions by the four-window system, 49 matched a reference exactly after normalization. The remaining 10 received either partial or zero token credit. An abstain-on-every-question baseline gets 50% exact match and 50% token F1 on this deliberately balanced sample.

## Reproduce and audit

From reasoning_harness, use the downloaded development JSON and run the following commands. The evidence extra supplies Matplotlib. The evaluator writes metrics and raw predictions into the output folder; the plotting script reads report.json from that folder.

~~~sh
python -m pip install -e ".[rag,evidence]"
python benchmarks/smallrag/evaluate.py dev-v2.0.json --output runs/smallrag-benchmark
python benchmarks/smallrag/plot.py runs/smallrag-benchmark
~~~

- [report.json](report.json) records calibration and evaluation metrics, both matrices per split, the article partition, dataset and weight hashes, package versions and machine information.
- [predictions.jsonl](predictions.jsonl) contains one row per question and configuration (480 rows). Use the article title and zero-based paragraph IDs to recover the exact inputs from the dataset. Each row includes the question ID, references, best span, offsets, margin, final prediction, retrieval hit and latency. An empty final prediction means abstention.
- [evaluate.py](evaluate.py) implements sampling, calibration and scoring. [plot.py](plot.py) regenerates both PNGs. [Model card](../../smallrag/model/README.md) documents the reader and local usage.
