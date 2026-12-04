"""Evaluate a fixed sample of SQuAD v2 dev with seven distractor paragraphs per question."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import platform
from time import perf_counter

import numpy as np
from pathlib import Path
import random
import re
import string
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from smallrag import MODEL, Reader


def words(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def score(prediction, references):
    pred = words(prediction)
    em, f1 = 0, 0
    for ref in references or [""]:
        gold = words(ref)
        em = max(em, int(pred == gold))
        common = (Counter(pred) & Counter(gold)).total()
        f1 = max(f1, 2 * common / (len(pred) + len(gold)) if pred or gold else 1)
    return em, f1


def cases(articles, count, seed):
    rng = random.Random(seed)
    pool = [(a, idx, q) for a in articles for idx,p in enumerate(a["paragraphs"]) for q in p["qas"]]
    selected = []
    for impossible in (False, True):
        selected.extend(rng.sample([v for v in pool if v[2]["is_impossible"] == impossible], count // 2))
    for article, idx, q in selected:
        paras = article["paragraphs"]
        others = [i for i in range(len(paras)) if i != idx]
        indices = [idx] + rng.sample(others, min(7,len(others)))
        rng.shuffle(indices)
        yield {str(i): paras[i]["context"] for i in indices}, q, str(idx), article["title"]



def measure(rows, threshold):
    matrix = [[0, 0], [0, 0]]  # rows: gold absent/present; columns: abstain/answer
    exacts, f1s, answer_f1 = [], [], []
    cited_correctly = retrieved = exact_answered = 0
    for row in rows:
        gold = row["references"]
        pred = row["span"] if row["margin"] > threshold else ""
        matrix[int(bool(gold))][int(bool(pred))] += 1
        em, f1 = score(pred, gold)
        exacts.append(em)
        f1s.append(f1)
        if gold:
            answer_f1.append(f1)
            exact_answered += em
            retrieved += row["gold_span_retrieved"]
            cited_correctly += bool(pred) and row["source"] == row["gold_source"]
    (tn, fp), (fn, tp) = matrix
    def pct(x, y):
        return round(100*x/y, 2) if y else None
    latency = [r["latency_ms"] for r in rows]
    return {"n": len(rows), "exact_match_pct": pct(sum(exacts), len(rows)),
            "token_f1_pct": pct(sum(f1s), len(rows)), "unanswerable_correct_pct": pct(tn, tn+fp),
            "answerable_exact_count": exact_answered, "answerable_token_f1_pct": pct(sum(answer_f1), tp+fn),
            "matrix": matrix, "answer_decision_precision_pct": pct(tp,tp+fp),
            "answer_decision_recall_pct": pct(tp,tp+fn), "answer_decision_f1_pct": pct(2*tp,2*tp+fp+fn),
            "gold_span_retrieval_pct": pct(retrieved,tp+fn), "correct_source_pct_of_answerable": pct(cited_correctly,tp+fn),
            "latency_p50_ms": round(float(np.median(latency)), 1), "latency_p95_ms": round(float(np.percentile(latency,95)), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    raw = args.dataset.read_bytes()
    articles = json.loads(raw)["data"]
    random.Random(440).shuffle(articles)
    reader = Reader()
    settings, records = {}, []
    result = {"dataset_sha256": hashlib.sha256(raw).hexdigest(), "dataset_articles": len(articles),
              "calibration_articles": [a["title"] for a in articles[:12]],
              "evaluation_articles": [a["title"] for a in articles[12:]],
              "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                          "cpu": platform.processor(), "onnxruntime": version("onnxruntime"),
                          "tokenizers": version("tokenizers"), "threads": 2},
              "assets": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in (MODEL/"reader.onnx", MODEL/"tokenizer.json")}}
    for split, subset, n in [("calibration", articles[:12], 80), ("evaluation", articles[12:], 160)]:
        rows = {1: [], 4: []}
        for docs, q, gold_source, title in cases(subset, n, 2026):
            for k in rows:
                start = perf_counter()
                r = reader.ask(docs, q["question"], k=k, min_margin=float("-inf"))
                elapsed = (perf_counter()-start)*1000
                windows = reader.retrieve(docs, q["question"], k)
                spans = q["answers"]
                hit = any(src == gold_source and lo <= a["answer_start"] and
                          a["answer_start"]+len(a["text"]) <= hi for src,lo,hi,_ in windows for a in spans)
                row = {"split": split, "k": k, "id": q["id"], "article": title, "question": q["question"],
                       "paragraph_ids": list(docs), "gold_source": gold_source, "references": [a["text"] for a in spans],
                       "span": r["answer"], "source": r["source"], "start": r["start"], "end": r["end"],
                       "margin": r["margin_over_no_answer"], "gold_span_retrieved": hit,
                       "latency_ms": round(elapsed, 3)}
                rows[k].append(row)
        for k, group in rows.items():
            if split == "calibration":
                settings[k] = max(range(-6, 11), key=lambda t: measure(group,t)["token_f1_pct"])
            result[f"{split}_top{k}"] = dict(margin=settings[k], **measure(group, settings[k]))
            for row in group:
                row["prediction"] = row["span"] if row["margin"] > settings[k] else ""
            records.extend(group)
        if split == "calibration":
            result["selected_k"] = max(rows, key=lambda k: result[f"calibration_top{k}"]["token_f1_pct"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
    (args.output/"report.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result["evaluation_top4"],indent=2))


if __name__ == "__main__":
    main()
