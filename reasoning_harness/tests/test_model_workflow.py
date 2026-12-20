import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import model_workflow as workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.args = Namespace(run=self.run_dir, project="tinylm", max_mb=1, target=None)
        self.model = self.run_dir / "model"
        self.model.mkdir()
        self.weights = self.model / "weights.pt"
        self.weights.write_bytes(b"weights")
        evaluation = self.run_dir / "eval"
        evaluation.mkdir()
        workflow.save(evaluation / "report.json", {
            "bits_per_character": 2.0, "scored_characters": 40,
            "split": {"sha256": {"test": "test-hash"}},
        })

    def test_matching_baseline_allows_lower_loss(self):
        baseline = {"metric": "bits_per_character", "cases": ["test-hash", 40], "score": 2.1}
        workflow.publish(self.args, ["weights.pt"], baseline)
        with ZipFile(self.run_dir / "export.zip") as archive:
            self.assertEqual(archive.read("weights.pt"), b"weights")

    def test_regression_and_changed_cases_block_export(self):
        for count, score in [(40, 1.9), (41, 2.1)]:
            baseline = {"metric": "bits_per_character", "cases": ["test-hash", count], "score": score}
            with self.assertRaises(SystemExit):
                workflow.publish(self.args, ["weights.pt"], baseline)
            self.assertFalse((self.run_dir / "export.zip").exists())
            self.assertEqual(json.loads((self.run_dir / "workflow.json").read_text())["status"], "rejected")

    def test_complete_archive_budget_includes_metadata_and_zip_headers(self):
        self.weights.write_bytes(bytes(999_990))
        (self.model / "config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(SystemExit, "ZIP"):
            workflow.publish(self.args, ["weights.pt", "config.json"], None)
        self.assertFalse((self.run_dir / "export.zip").exists())
        self.assertFalse((self.run_dir / "export.tmp").exists())

    def test_mined_candidate_must_beat_parent(self):
        self.args.project = "arena"
        self.args.mine_from = self.weights
        self.args.test = self.run_dir / "test.jsonl"
        self.args.test.write_text("{}")
        self.args.limit = 1
        (self.run_dir / "retrain.jsonl").touch()
        workflow.save(self.model / "manifest.json", {"kind": "queens"})
        workflow.save(self.run_dir / "parent.json", {"score": 1.0, "cases": 1})
        row = {"results": {"neural:trained": {"solved": True}}}
        (self.run_dir / "eval/records.jsonl").write_text(json.dumps(row))
        with self.assertRaisesRegex(SystemExit, "did not improve"):
            workflow.publish(self.args, ["weights.pt"], None)
        self.assertFalse((self.run_dir / "export.zip").exists())

    def test_mcnemar_counts_discordant_puzzles(self):
        self.assertEqual(workflow.mcnemar([True, True, False], [True, False, True]), (1, 1, 1.0))
        wins, losses, p_value = workflow.mcnemar([True] * 10, [False] * 10)
        self.assertEqual((wins, losses), (10, 0))
        self.assertAlmostEqual(p_value, 2 / 1024)

    def mined_run(self, parent, candidate):
        self.args.project = "arena"
        self.args.mine_from = self.weights
        self.args.test = self.run_dir / "test.jsonl"
        self.args.test.write_text("{}")
        self.args.limit = len(parent)
        self.args.alpha = 0.05
        (self.run_dir / "retrain.jsonl").touch()
        workflow.save(self.model / "manifest.json", {"kind": "zip"})
        workflow.save(self.run_dir / "parent.json", {"score": sum(parent) / len(parent), "cases": len(parent), "solved": parent})
        rows = [{"index": i, "results": {"neural:trained": {"solved": s}}} for i, s in enumerate(candidate)]
        (self.run_dir / "eval/records.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def test_small_gain_over_parent_is_not_enough(self):
        self.mined_run([True] * 30 + [False] * 70, [True] * 31 + [False] * 69)
        with self.assertRaisesRegex(SystemExit, "not significant"):
            workflow.publish(self.args, ["weights.pt"], None)
        self.assertFalse((self.run_dir / "export.zip").exists())

    def test_significant_gain_over_parent_is_published(self):
        self.mined_run([True] * 30 + [False] * 70, [True] * 50 + [False] * 50)
        workflow.publish(self.args, ["weights.pt"], None)
        entry = json.loads((self.run_dir / "workflow.json").read_text())
        self.assertEqual((entry["status"], entry["wins"], entry["losses"]), ("accepted", 20, 0))

    def test_copied_arena_puzzle_is_rejected_even_with_a_new_seed(self):
        row = {"kind": "queens", "regions": [[n] * 4 for n in range(4)], "solution": [1, 3, 0, 2]}
        self.args.data = self.run_dir / "train.jsonl"
        self.args.test = self.run_dir / "test.jsonl"
        self.args.data.write_text(json.dumps(row))
        self.args.test.write_text(json.dumps(dict(row, seed=42)))
        with self.assertRaisesRegex(SystemExit, "disjoint"):
            workflow.arena_data(self.args)

    def test_size_cap_allows_up_to_one_gigabyte(self):
        self.weights.write_bytes(bytes(1_500_000))
        self.args.max_mb = 2
        workflow.publish(self.args, ["weights.pt"], None)
        self.assertTrue((self.run_dir / "export.zip").exists())
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            workflow.main(["tinylm", "--run", str(self.run_dir / "big"), "--max-mb", "1001"])
        # 1000 passes the cap check and fails later, on the missing baseline.
        with self.assertRaises(FileNotFoundError):
            workflow.main(["tinylm", "--run", str(self.run_dir / "big"), "--max-mb", "1000",
                           "--baseline", str(self.run_dir / "missing")])
        self.assertFalse((self.run_dir / "big").exists())

    @patch("model_workflow.shutil.which", return_value="grad")
    @patch("model_workflow.subprocess.run")
    def test_grad_plan_only_invokes_local_planner(self, run, which):
        run.return_value.returncode = 0
        run.return_value.stdout = b'{"ok":true,"data":{"device":{"id":"cpu"}}}'
        data = self.run_dir / "train.jsonl"
        data.touch()
        plan = self.run_dir / "plan"
        workflow.main(["grad", "--plan", "--model", "test/tiny-qwen3", "--run", str(plan), "--data", str(data)])
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[:3], ["grad", "train", "--local"])
        self.assertIn("--plan", command)
        self.assertTrue((plan / "plan.json").exists())
        self.assertFalse((plan / "export.zip").exists())
