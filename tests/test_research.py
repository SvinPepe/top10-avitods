from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

from avitods.config import read_json, save_json, sha
from avitods.data import load_train
from experiments import history, memory, preconfirm, runner
from experiments.__main__ import main
from tests.test_preconfirm import SyntheticStudy


class TaskTest(unittest.TestCase):
    def test_screening_is_separate_from_execution_status(self):
        for interval, recall, expected in (
                ((-0.01, 0.01), 0.6, "inconclusive"), ((0, 0.01), 0.6, "inconclusive"),
                ((0.01, 0.02), 0.6, "promising"), ((0.01, 0.02), 0.5, "recall_drop"),
                ((-0.02, -0.01), 0.6, "worse")):
            self.assertEqual(history.verdict(dict(interval=interval, contact_recall=recall), 0.6),
                             expected)

    def test_roles_do_not_touch_data_or_journal(self):
        for role, model, effort in (("lead", "gpt-6.3-astra", "persistent"),
                                    ("researcher", "gpt-6.2-sol", "xhigh")):
            with redirect_stdout(StringIO()) as out:
                main(["task", role, "--name", role, "--focus", "my question"], paths=None)
            task = json.loads(out.getvalue())
            self.assertEqual((task["model"], task["reasoning_effort"]), (model, effort))
            self.assertEqual(task["fork_turns"], "none")
            self.assertIn("my question", task["message"])
            self.assertIn("experiments brief", task["message"])


class ResearchTest(SyntheticStudy):
    def setUp(self):
        super().setUp()
        self.db = self.enterContext(memory.journal(self.paths))
        self.control = self.paths.file("select", preconfirm.PARENT)
        self.checksum = sha(self.control)
        with redirect_stdout(StringIO()), patch(
                "avitods.pipeline.git_state", return_value=dict(commit="fixture", status="")):
            preconfirm.run(history.STUDY, self.paths)
        self.path = self.paths.file("comparison", history.STUDY)
        self.proposal = dict(id="X1", author="researcher", hypothesis="Check a combination",
                             parent="H4", sources=["H1"],
                             changes={"features": ["phrase"], "depth": 3, "trees": 4})

    def cli(self, *args):
        with redirect_stdout(StringIO()) as out:
            main(list(args), self.paths)
        return out.getvalue()

    def test_roundtrip(self):
        proposal = self.root / "spec.json"
        save_json(proposal, self.proposal)
        with patch("avitods.data._read", side_effect=AssertionError):
            self.cli("bootstrap")
            self.cli("bootstrap")
            self.assertIn("H3 [+ H2]", self.cli("tree"))
            idea = json.loads(self.cli("propose", str(proposal)))
        self.assertTrue(idea["config"]["offset"])
        self.assertEqual(idea["config"]["features"], ["phrase"])
        with patch.object(runner, "load_train", wraps=load_train) as loader:
            result = json.loads(self.cli("run", "x1", "--run-id", "try1"))
            loader.assert_called_once_with("select", "try1", self.paths)
        artifacts = result["artifacts"]
        self.assertIn("Fitting", Path(artifacts["log"]).read_text(encoding="utf-8"))
        report = read_json(Path(artifacts["report"]))
        self.assertTrue(report["complete"])
        self.assertEqual(report["result"]["per_search_sha256"], sha(Path(artifacts["per_search"])))
        self.assertEqual(result["metrics"]["searches"], 3)
        self.assertEqual(result["metrics"]["confidence"], 0.95)
        self.assertEqual(sha(self.control), self.checksum)
        self.assertFalse(self.paths.file("holdout").exists())
        self.assertFalse(self.paths.file("select", "try1").exists())
        self.cli("review", "try1", "park", "--conclusion", "tiny", "--next-step", "wait")
        ideas = json.loads(self.cli("brief"))["ideas"]
        self.assertEqual(len(ideas), 6)
        self.assertEqual(ideas[-1]["runs"][0]["reviews"][0]["conclusion"], "tiny")
        with self.assertRaises(FileExistsError):
            self.cli("run", "X1", "--run-id", "try1")
        with self.assertRaisesRegex(ValueError, "Already registered as X1"):
            self.cli("propose", str(proposal))
        with self.assertRaisesRegex(ValueError, "Already registered as H4"):
            runner.propose(self.db, self.paths,
                           dict(self.proposal, id="X2", parent="E11", changes={"offset": True}))
        demo = json.loads(self.cli("propose", "experiments/example.json"))
        self.assertTrue(demo["config"]["offset"])
        self.assertEqual(demo["config"]["features"], ["distance_rank"])

    def test_failure_and_exclusivity(self):
        history.bootstrap(self.db, self.paths)
        with patch.object(runner, "measure", side_effect=RuntimeError("fit failed")):
            with self.assertRaisesRegex(RuntimeError, "fit failed"):
                runner.run(self.db, self.paths, "H2", "r1")
        failure = next(i for i in memory.brief(self.db) if i["id"] == "H2")["runs"][-1]
        self.assertEqual(failure["status"], "failed")
        self.assertIsNone(failure["metrics"])
        self.assertIn("fit failed", Path(failure["artifacts"]["log"]).read_text(encoding="utf-8"))
        memory.start(self.db, "pending", "H1", {"git": {"commit": "test"}, "artifacts": {}})
        with self.assertRaises(sqlite3.IntegrityError):
            self.cli("run", "H2", "--run-id", "other")
        with memory.worker(self.paths), self.assertRaisesRegex(RuntimeError, "busy"):
            self.cli("interrupt", "pending", "--reason", "still active")
        self.cli("interrupt", "pending", "--reason", "worker gone")
        with self.assertRaises(ValueError):
            self.cli("interrupt", "r1", "--reason", "closed")
        self.cli("run", "H2", "--run-id", "r2")
        self.assertIn("r2  completed", self.cli("tree"))

    def test_forbidden_and_invalid(self):
        history.bootstrap(self.db, self.paths)
        for changes in ({"stage": "holdout"}, {"trees": True}, {"features": ["target"]},
                        {"learning_rate": float("nan")}, {}, {"command": "train"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runner.propose(self.db, self.paths, dict(self.proposal, changes=changes))
        with self.assertRaises(ValueError):
            runner.propose(self.db, self.paths, dict(self.proposal, sources=["unknown"]))
        with self.assertRaises(ValueError):
            runner.run(self.db, self.paths, "H1", "../escape")
        with patch.object(runner, "load_train", side_effect=AssertionError):
            for stage in ("holdout", "confirm"):
                path = self.paths.file(stage, preconfirm.PARENT).with_suffix(".reserved")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                with self.assertRaises(PermissionError):
                    runner.run(self.db, self.paths, "H1", stage)
                path.unlink()

    def test_import_rejects_changed_results(self):
        report = read_json(self.path)
        report["results"]["H3"]["ndcg"] += 0.001
        save_json(self.path, report)
        with self.assertRaisesRegex(ValueError, "Inconsistent result"):
            history.bootstrap(self.db, self.paths)
        self.assertFalse(memory.brief(self.db))
        self.path.with_name("per_search.csv").write_text("broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            history.bootstrap(self.db, self.paths)
