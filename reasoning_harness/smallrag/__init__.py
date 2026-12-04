"""Offline retrieval and extractive question answering over supplied English text."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = Path(__file__).with_name("model")
STOP = set("a an and are as at be by did do does for from how in is it of on or that the to was were what when where which who why with".split())


def terms(text):
    return Counter(w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOP)


class Reader:
    def __init__(self, model=MODEL):
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model / "reader.onnx"), options, providers=["CPUExecutionProvider"])

    def passages(self, documents):
        passages = []
        for source, text in documents.items():
            for para in re.finditer(r"\S[^\n]*(?:\n(?!\s*\n)[^\n]+)*", text):
                encoded = self.tokenizer.encode(para.group(), add_special_tokens=False)
                for i in range(0, len(encoded.ids), 152):
                    offsets = encoded.offsets[i:i + 192]
                    start = para.start() + offsets[0][0]
                    end = para.start() + offsets[-1][1]
                    passages.append((source, start, end, terms(text[start:end])))
                    if i + 192 >= len(encoded.ids):
                        break
        return passages

    def retrieve(self, documents, question, k):
        passages = self.passages(documents)
        if not passages:
            return []
        query = terms(question)
        df = Counter(term for _, _, _, counts in passages for term in counts)
        avg = max(1, sum(counts.total() for _, _, _, counts in passages) / len(passages))

        def bm25(passage):
            counts = passage[3]
            norm = 1.2 * (0.25 + 0.75 * counts.total() / avg)
            return sum(math.log1p((len(passages) - df[t] + 0.5) / (df[t] + 0.5)) *
                       counts[t] * 2.2 / (counts[t] + norm) for t in query if t in counts)

        return sorted(passages, key=bm25, reverse=True)[:k]

    def ask(self, documents, question, k=4, min_margin=7.0):
        if not question.strip() or k < 1:
            raise ValueError("Supply a question and a positive passage count")
        passages = self.retrieve(documents, question, k)
        result = {"answer": None, "source": None, "reason": "Insufficient evidence in the supplied text."}
        if not passages:
            return result
        qids = self.tokenizer.encode(question, add_special_tokens=False).ids
        if len(qids) > 256:
            raise ValueError("Question exceeds 256 wordpieces")
        cls, sep = (self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]"))
        prefix = [cls, *qids, sep]
        best = min_margin
        for src, start, end, _ in passages:
            chunk = documents[src][start:end]
            enc = self.tokenizer.encode(chunk, add_special_tokens=False)
            ids = np.array([prefix + enc.ids + [sep]], dtype=np.int64)
            types = np.ones_like(ids)
            types[:, :len(prefix)] = 0
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": types}
            a, b = self.session.run(["start_logits", "end_logits"], {x.name: feed[x.name] for x in self.session.get_inputs()})
            lo, hi = a[0, len(prefix):-1], b[0, len(prefix):-1]
            scores = lo[:, None] + hi[None, :]
            positions = np.arange(len(lo))
            lengths = positions[None, :] - positions[:, None]
            scores[(lengths < 0) | (lengths >= 32)] = -np.inf
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            margin = float(scores[i, j] - (a[0, 0] + b[0, 0]))
            if margin > best:
                best = margin
                left, right = start + enc.offsets[i][0], start + enc.offsets[j][1]
                result = {"answer": documents[src][left:right], "source": src, "start": left, "end": right,
                          "passage": chunk, "margin_over_no_answer": round(margin, 3)}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="inline source text")
    inputs.add_argument("--file", type=Path, nargs="+", help="one or more UTF-8 text files")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    try:
        docs = {"input": args.text} if args.text is not None else {str(p): p.read_text(encoding="utf-8-sig") for p in args.file}
        print(json.dumps(Reader().ask(docs, args.question), indent=2, ensure_ascii=True))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
