import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import torch

from tinylm import data
from tinylm.bench import distinct_4grams, page, real_words, transformer_bpc, word_vocab
from tinylm.model import PRESETS, Config, TinyLM
from tinylm.ngram import KneserNey, Unigram, bits_per_char
from tinylm.train import load, train

VOCAB = data.Vocab("".join(sorted(data.KEEP)))


class ModelTests(unittest.TestCase):
    def test_parameter_counts_match_the_video_exactly(self):
        self.assertEqual(len(VOCAB), 29)
        self.assertEqual(TinyLM(Config(29, **PRESETS["t0"])).parameters_count(), 345_725)
        self.assertEqual(TinyLM(Config(29, **PRESETS["ablation"])).parameters_count(), 5_597)

    def test_future_characters_never_change_earlier_logits(self):
        torch.manual_seed(0)
        model = TinyLM(Config(29, ctx=16, dim=32, heads=4, layers=2)).eval()
        x = torch.randint(29, (1, 16))
        y = x.clone()
        y[0, 9:] = (y[0, 9:] + 5) % 29
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x)[0, :9], model(y)[0, :9], atol=1e-5))
            self.assertFalse(torch.allclose(model(x)[0, 9:], model(y)[0, 9:], atol=1e-5))

    def test_generation_is_deterministic_for_a_seed(self):
        torch.manual_seed(0)
        model = TinyLM(Config(29, ctx=16, dim=32, layers=1)).eval()
        self.assertEqual(page(model, VOCAB, 0.8, n=60), page(model, VOCAB, 0.8, n=60))
        self.assertEqual(len(page(model, VOCAB, 0.8, n=60)), 60)


class ScoringTests(unittest.TestCase):
    def brute_bpc(self, model, ids):
        total = 0.0
        with torch.no_grad():
            for i in range(1, len(ids)):
                x = torch.tensor([ids[max(0, i - model.config.ctx):i]])
                total -= float(torch.log_softmax(model(x)[0, -1], -1)[ids[i]])
        return total / math.log(2) / (len(ids) - 1)

    def test_sliding_window_bpc_equals_per_character_scoring(self):
        torch.manual_seed(1)
        model = TinyLM(Config(29, ctx=12, dim=32, heads=4, layers=2)).eval()
        ids = [random.Random(2).randrange(29) for _ in range(75)]
        exact = self.brute_bpc(model, ids)
        self.assertAlmostEqual(transformer_bpc(model, ids, stride=1, batch=7), exact, places=5)
        self.assertAlmostEqual(transformer_bpc(model, ids[:9]), self.brute_bpc(model, ids[:9]), places=5)
        # stride s: positions a … b share the window ending at b, so position i sees data[b − ctx : i]
        ctx, n, stride, total = 12, len(ids), 6, 0.0
        with torch.no_grad():
            for i in range(1, n):
                start = 0
                if i > ctx:
                    a = ctx + 1 + ((i - ctx - 1) // stride) * stride
                    start = min(a + stride - 1, n - 1) - ctx
                total -= float(torch.log_softmax(model(torch.tensor([ids[start:i]]))[0, -1], -1)[ids[i]])
        self.assertAlmostEqual(transformer_bpc(model, ids, stride=stride), total / math.log(2) / (n - 1), places=5)
        ablation = TinyLM(Config(29, **PRESETS["ablation"])).eval()
        self.assertAlmostEqual(transformer_bpc(ablation, ids), self.brute_bpc(ablation, ids), places=5)

    def test_kneser_ney_distributions_sum_to_one(self):
        text = data.video_corpus()[:20_000]
        rng = random.Random(3)
        for order in (1, 2, 4, 6):
            model = KneserNey(text, order, VOCAB.chars)
            for _ in range(25):
                i = rng.randrange(len(text))
                history = text[max(0, i - 8):i] + ("" if rng.random() < .7 else "zqx")  # seen and unseen contexts
                self.assertAlmostEqual(sum(model.distribution(history).values()), 1.0, places=9)

    def test_unigram_bpc_by_hand(self):
        model = Unigram("aab", "ab")  # p(a) = 3/5, p(b) = 2/5
        expected = -(math.log2(2 / 5) + math.log2(3 / 5)) / 2  # scores "b", "a" of "aba"
        self.assertAlmostEqual(bits_per_char(model, "aba"), expected)

    def test_kneser_ney_learns_structure(self):
        text = data.video_corpus()
        train_text, held = text[:300_000], text[300_000:330_000]
        uni = bits_per_char(Unigram(train_text, VOCAB.chars), held)
        tri = bits_per_char(KneserNey(train_text, 3, VOCAB.chars), held)
        self.assertLess(tri, uni - 0.5)

    def test_real_words_matches_the_video_formula(self):
        words = word_vocab("the cat sat on a mat")
        self.assertEqual(words, {"the", "cat", "sat", "on", "mat"})
        # letters in known words: the(3) + cat(3) = 6; all letters incl. single "a" and "zzz": 3+3+1+3 = 10
        self.assertEqual(real_words("the cat a zzz.", words), 60)
        self.assertEqual(real_words("", words), 0)
        self.assertAlmostEqual(distinct_4grams("abababab"), 2 / 5)


class DataTests(unittest.TestCase):
    def test_video_cleaning_and_vocabulary(self):
        self.assertEqual(data.clean_video("Hello,\n  World! (x)"), "hello, world x")
        text = data.video_corpus()
        self.assertGreater(len(text), 300_000)
        self.assertEqual(data.Vocab.from_text(text), VOCAB)

    def test_split_is_by_whole_document_deterministic_and_disjoint(self):
        texts, manifest = data.pydoc_split(seed=0)
        again, _ = data.pydoc_split(seed=0)
        self.assertEqual(texts, again)
        parts = manifest["documents"]
        names = parts["train"] + parts["val"] + parts["test"]
        self.assertEqual(len(names), len(set(names)))
        topics = {n for n, t in data.pydoc_topics().items() if data.clean_video(t)}
        self.assertEqual(set(names), topics)
        total = sum(manifest["characters"].values())
        for part in ("val", "test"):
            self.assertGreater(manifest["characters"][part], 0.08 * total)


class TrainingTests(unittest.TestCase):
    def test_resume_equals_an_uninterrupted_run(self):
        ids = VOCAB.encode(data.video_corpus()[:5_000])
        config = Config(29, ctx=16, dim=32, heads=4, layers=1)
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a", Path(folder) / "b"
            train(a, ids, config, steps=12, seed=5, threads=1, log_every=0)
            train(b, ids, config, steps=7, seed=5, threads=1, log_every=0)
            train(b, ids, config, steps=12, resume=True, threads=1, log_every=0)
            for key, value in load(a).state_dict().items():
                self.assertTrue(torch.equal(value, load(b).state_dict()[key]), key)
            self.assertEqual(len((b / "metrics.jsonl").read_text().splitlines()), 12)
            manifest = json.loads((a / "manifest.json").read_text())
            self.assertEqual(manifest["model"]["parameters"], load(a).parameters_count())
            with self.assertRaises(ValueError):
                train(a, ids, config, steps=3, threads=1, log_every=0)  # not a fresh directory


if __name__ == "__main__":
    unittest.main()


class ByteNgramTests(unittest.TestCase):
    def test_numpy_kneser_ney_matches_the_reference_position_by_position(self):
        import numpy as np
        from tinylm.ngram import position_bits
        from tinylm.ngram_np import FastKneserNey
        rng = random.Random(4)
        words = ["the ", "cat ", "sat ", "on ", "mat. ", "Über ", "naïve ", "\n", "3.14 "]
        text = "".join(rng.choice(words) for _ in range(3000)).encode("utf-8")
        train_bytes, chunk = text[:12_000], text[12_000:12_900]
        latin = lambda b: b.decode("latin-1")  # one character per byte, for the dict-based reference
        vocab = "".join(chr(i) for i in range(256))
        for order in (1, 2, 3, 5, 7):
            fast = FastKneserNey(np.frombuffer(train_bytes, np.uint8), order).position_bits(np.frombuffer(chunk, np.uint8))
            slow = position_bits(KneserNey(latin(train_bytes), order, vocab), latin(chunk))
            self.assertEqual(len(fast), len(slow))
            self.assertLess(max(abs(a - b) for a, b in zip(fast, slow)), 1e-9, order)
        with self.assertRaises(ValueError):
            FastKneserNey(np.frombuffer(train_bytes, np.uint8), 8)  # 256**8 would overflow uint64

    def test_byte_model_parameter_count(self):
        self.assertEqual(TinyLM(Config(256, **PRESETS["t0"])).parameters_count(), 389_536)
        self.assertEqual(data.ByteVocab().decode(data.ByteVocab().encode("Café ok")), "Café ok")


class MixtureTests(unittest.TestCase):
    def test_mixture_endpoints_and_convexity(self):
        import numpy as np
        from tinylm.milestones import mix_bits
        rng = np.random.default_rng(0)
        a, b = rng.uniform(0.01, 12, 500), rng.uniform(0.01, 12, 500)
        self.assertTrue(np.allclose(mix_bits(a, b, 1.0), a))
        self.assertTrue(np.allclose(mix_bits(a, b, 0.0), b))
        for lam in (0.01, 0.3, 0.5, 0.9, 0.99):
            m = mix_bits(a, b, lam)
            self.assertTrue(np.all(m <= np.maximum(a, b) + 1e-12))   # never worse than the worse model
            self.assertTrue(np.all(m >= np.minimum(a, b) - 1e-12))   # never better than the better one
            direct = -np.log2(lam * 2.0 ** -a + (1 - lam) * 2.0 ** -b)
            self.assertTrue(np.allclose(m, direct))
