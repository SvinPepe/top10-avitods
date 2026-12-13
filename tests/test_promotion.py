from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from avitods import pipeline
from avitods.data import frozen, same_inputs
from experiments import history, memory, preconfirm, promotion, runner
from tests.test_preconfirm import SyntheticStudy


class PromotionTest(SyntheticStudy):
    def test_replay_freeze_and_inference(self):
        with redirect_stdout(StringIO()), patch.object(
                pipeline, "git_state", return_value=dict(commit="fixture", status="")):
            preconfirm.run(history.STUDY, self.paths)
        with memory.journal(self.paths) as db:
            history.bootstrap(db, self.paths)
            runner.propose(db, self.paths, dict(id="candidate", parent="H4", author="test",
                          hypothesis="age and pctr", changes={"trees": 4, "features": [
                              "robust_price", "mul__log_age__pctr_z"]}))
            clean = dict(commit="fixture", status="")
            with patch.object(pipeline, "git_state", return_value=clean), patch.object(
                    runner, "git_state", return_value=clean):
                runner.run(db, self.paths, "candidate", "source")
            result = promotion.replay(db, self.paths, "source", "promoted")
            self.assertEqual(result["official"]["searches"], 3)
            with patch.object(promotion, "load_train", side_effect=AssertionError("unexpected data read")):
                promoted = promotion.freeze(db, self.paths, "promoted")
            self.assertEqual(frozen(self.paths, "promoted")["solution_id"], promoted["solution_id"])
        self.assertTrue(pipeline.validate("confirm", "promoted", self.paths)["passed"])
        with self.assertRaisesRegex(PermissionError, "exploration is closed"):
            runner.check_open(self.paths)
        self.assertTrue(pipeline.validate("holdout", "promoted", self.paths)["passed"])
        self.assertTrue(pipeline.validate("reproduce", "promoted", self.paths)["passed"])
        self.assertTrue(pipeline.train("promoted", self.paths)["passed"])
        first = pipeline.predict("promoted", self.paths)
        second = pipeline.predict("promoted", self.paths)
        self.assertEqual(first["sha256"], second["sha256"])
        with patch("avitods.data.component_code", return_value="changed"):
            with self.assertRaisesRegex(PermissionError, "research component"):
                frozen(self.paths, "promoted")

    def test_missing_code_is_rejected(self):
        self.assertFalse(same_inputs({}, {"code": "unknown"}))
