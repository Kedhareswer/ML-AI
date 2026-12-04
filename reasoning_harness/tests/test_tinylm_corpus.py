import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tinylm import corpus

BOOK = """The Project Gutenberg eBook of Example

This eBook is for the use of anyone anywhere in the United States.

*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***

{body}

*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***

Updated editions will replace the previous one. Project Gutenberg is a registered trademark.
"""


class CorpusTests(unittest.TestCase):
    def test_gutenberg_header_and_footer_are_removed(self):
        body = corpus.strip_gutenberg(BOOK.format(body="Chapter one.\n\nIt was a dark night."))
        self.assertEqual(corpus.normalise(body), "Chapter one.\n\nIt was a dark night.")
        self.assertIsNone(corpus.strip_gutenberg("No markers here."))

    def test_build_splits_whole_documents_and_records_sources(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            docs_zip = folder / "docs.zip"
            with zipfile.ZipFile(docs_zip, "w") as archive:
                for i in range(12):
                    archive.writestr(f"python-docs-text/library/mod{i}.txt", f"Module {i}\r\n\r\n" + "Text about modules. " * 40)
                archive.writestr("python-docs-text/tiny.txt", "too short")
            shard = folder / "en-00000.parquet"
            books = [BOOK.format(body=f"Book {i}. " + "A sentence of prose. " * 1200) for i in range(30)]
            books.append(books[0])  # duplicate book is dropped
            books.append("A file without Gutenberg markers.")
            books.append(BOOK.format(body="Another edition. " + "Different prose here. " * 1200))
            ids = [f"{i}-0" for i in range(len(books) - 1)] + ["5-0"]  # same id as book 5, different text: kept
            pq.write_table(pa.table({"id": ids, "text": books}), shard)
            manifest = corpus.build(folder / "pubtext", docs_zip, [shard])
            out = folder / "pubtext"
            names = sum(manifest["documents"].values(), [])
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len([n for n in names if n.startswith("python-docs:")]), 12)
            self.assertEqual(len([n for n in names if n.startswith("gutenberg:")]), 31)
            self.assertIn("gutenberg:5-0#2", names)
            self.assertEqual(manifest["skipped_books"], {"no_markers": 1, "too_short": 0, "duplicate": 1})
            self.assertTrue(all(manifest["documents"][p] for p in ("train", "val", "test")))
            text = (out / "train.txt").read_text(encoding="utf-8")
            self.assertNotIn("Project Gutenberg", text)
            self.assertNotIn("\r", text)
            self.assertEqual(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sha256"], manifest["sha256"])
            self.assertEqual({f["source"] for f in manifest["files"]}, {"python-docs", "gutenberg"})
            self.assertTrue(all(len(f["sha256"]) == 64 and f["licence"] for f in manifest["files"]))
            with self.assertRaises(ValueError):
                corpus.build(out, docs_zip)  # never overwrites

    def test_byte_ids_round_trip(self):
        text = "Café – naïve 3.14"
        self.assertEqual(bytes(corpus.byte_ids(text)).decode("utf-8"), text)
        self.assertTrue(all(0 <= b < 256 for b in corpus.byte_ids(text)))


if __name__ == "__main__":
    unittest.main()


class PubTextM1SmokeTests(unittest.TestCase):
    def test_m1_pubtext_runs_end_to_end_on_a_tiny_corpus(self):
        import random
        from tinylm import milestones
        rng = random.Random(0)
        words = ["The ", "river ", "ran ", "past ", "the ", "old ", "mill, ", "and ", "Café ", "évite. ", "\n\n"]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            corpus_dir = folder / "pubtext"
            corpus_dir.mkdir()
            for part, n in (("train", 20_000), ("val", 3_000), ("test", 3_000)):
                (corpus_dir / f"{part}.txt").write_text("".join(rng.choice(words) for _ in range(n)), encoding="utf-8")
            (corpus_dir / "manifest.json").write_text(json.dumps({"sha256": {"train": "x"}}), encoding="utf-8")
            report = milestones.m1_pubtext(folder / "out", folder / "runs", corpus_dir, prefix_bytes=60_000, seeds=(0,),
                                           threads=1, steps=6, orders=(2, 3), chunks=4, chunk_len=400)
            models = report["models"]
            self.assertEqual(set(models), {"uniform", "unigram", "kneser_ney", "t0_untrained", "t0"})
            self.assertEqual(models["uniform"]["test_bpb"], 8.0)
            self.assertLess(models["kneser_ney"]["test_bpb"], models["unigram"]["test_bpb"])
            self.assertEqual(models["t0"]["parameters"], 389_536)
            self.assertTrue((folder / "out" / "report.md").read_text(encoding="utf-8").startswith("# tinylm M1 (PubText"))
            chunks = json.loads((folder / "out" / "eval_chunks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(chunks["test"]["offsets"]), 4)
            offsets = chunks["test"]["offsets"]
            self.assertTrue(all(b - a >= 400 for a, b in zip(offsets, offsets[1:])))  # non-overlapping

    def test_m2_rung_compares_against_m1_on_the_same_chunks(self):
        import random
        from tinylm import milestones
        rng = random.Random(1)
        words = ["The ", "river ", "ran ", "past ", "the ", "old ", "mill, ", "and ", "Café ", "évite. ", "\n\n"]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            corpus_dir = folder / "pubtext"
            corpus_dir.mkdir()
            for part, n in (("train", 30_000), ("val", 3_000), ("test", 3_000)):
                (corpus_dir / f"{part}.txt").write_text("".join(rng.choice(words) for _ in range(n)), encoding="utf-8")
            (corpus_dir / "manifest.json").write_text(json.dumps({"sha256": {"train": "x"}}), encoding="utf-8")
            milestones.m1_pubtext(folder / "m1", folder / "runs-m1", corpus_dir, prefix_bytes=40_000, seeds=(0,),
                                  threads=1, steps=4, orders=(2, 3), chunks=4, chunk_len=400)
            report = milestones.m2_rung(folder / "m2", folder / "runs-m2", corpus_dir, prefix_bytes=90_000, seeds=(0, 1),
                                        base_seeds=(0,), threads=1, orders=(2, 3), chunks=4, chunk_len=400,
                                        m1_report=folder / "m1" / "report.json")
            self.assertEqual(report["failures"], [])
            self.assertEqual(set(report["models"]), {"kneser_ney", "t0_0mb", "t1_0mb"})
            self.assertEqual(report["models"]["t1_0mb"]["parameters"], 875_264)
            self.assertEqual(report["models"]["t1_0mb"]["scoring_stride"], 16)
            self.assertEqual(report["models"]["t0_0mb"]["scoring_stride"], 1)
            self.assertIn("More data, same model", (folder / "m2" / "report.md").read_text(encoding="utf-8"))
            mix = milestones.m3_mix(folder / "m3", folder / "runs-m2", corpus_dir, folder / "m2" / "report.json", seeds=(0, 1),
                                    bootstrap=200)
            self.assertEqual(mix["failures"], [])
            self.assertEqual(set(mix["seeds"]), {"0", "1"})
            for s in mix["seeds"].values():
                self.assertLessEqual(s["A"]["val_bpb"], min(s["t1_val_bpb"], s["val_curve"][-1]) + 1e-9)
                self.assertTrue(0.0 <= s["A"]["lambda"] <= 1.0)
            self.assertIn("Headline (A)", (folder / "m3" / "report.md").read_text(encoding="utf-8"))
            (folder / "pubtext" / "test.txt").write_text("changed text " * 400, encoding="utf-8")
            with self.assertRaises(ValueError):  # held-out chunks must match M1's exactly
                milestones.m2_rung(folder / "m2b", folder / "runs-m2b", corpus_dir, prefix_bytes=90_000, chunks=4,
                                   chunk_len=400, m1_report=folder / "m1" / "report.json")
