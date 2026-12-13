from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from avitods.config import read_json
from avitods.pipeline import probe_data
from experiments import adaptive, cycle, history, lgb_offset, memory, preconfirm, runner
from tests.test_preconfirm import SyntheticStudy


class OffsetStudy(SyntheticStudy):
    def test_init_and_prediction(self):
        data = probe_data(True)
        data.X["pctr"] = np.linspace(0, 1, len(data.X))
        prior = preconfirm.initial_score(data)
        with patch.object(lgb_offset.lgb, "train", wraps=lgb_offset.lgb.train) as train:
            model = lgb_offset.fit(data)
        np.testing.assert_array_equal(train.call_args.args[1].get_init_score(), prior)
        raw = lgb_offset.lightgbm.predict(model, data, lgb_offset.TREES)
        self.assertGreater(np.ptp(raw), 0)
        np.testing.assert_array_equal(lgb_offset.predict(model, data), raw + prior)
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            lgb_offset.evaluate_blend(data, raw, "wrong", None, {})

    def test_paired_cycle(self):
        clean = dict(commit="fixture", status="")
        with (redirect_stdout(StringIO()), memory.journal(self.paths) as db,
              patch("avitods.pipeline.git_state", return_value=clean),
              patch.object(cycle, "git_state", return_value=clean),
              patch.object(runner, "git_state", return_value=clean)):
            preconfirm.run(history.STUDY, self.paths)
            history.bootstrap(db, self.paths)
            def register(name, parent, **changes):
                runner.propose(db, self.paths, dict(id=name, parent=parent, changes=changes,
                                                   hypothesis="test", author="test"))
            register("lead", "H4", trees=5, features=["robust_price"])
            runner.run(db, self.paths, "lead", "initial")
            register("solo", "lead", comparison=lgb_offset.SOLO)
            register("blend", "lead", comparison=lgb_offset.BLEND)
            opts = cycle.settings("pair", "test", 2, 2, ideas=["solo", "blend"])
            state = cycle.run(db, self.paths, opts)
            self.assertEqual((state["attempts"], state["calls"]), (2, 0))
            cards = {c["id"]: c["config"] for c in adaptive.compact(db)["ideas"]}
            self.assertEqual(cards["solo"]["comparison"], lgb_offset.SOLO)
            self.assertEqual(cards["blend"]["comparison"], lgb_offset.BLEND)
            folder = self.paths.outputs / "research" / "runs"
            solo, blend = [read_json(folder / name / "report.json")["result"]
                           for name in ("pair-r001", "pair-r002")]
            self.assertEqual(solo["prediction_sha256"], blend["comparison"]["lgb_prediction_sha256"])
            self.assertEqual(blend["comparison"]["equal_rank"]["searches"], 3)
