from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from avitods.config import KEYS, read_json
from avitods.data import load_train
from avitods.features import dataset, fit_feature_schema
from avitods.models import configuration
from avitods.pipeline import probe_data
from experiments import adaptive, cycle, esci, history, memory, preconfirm, runner
from tests.fixtures import fixture
from tests.test_preconfirm import SyntheticStudy


class EsciTests(SyntheticStudy):
    def test_multiclass_baseline_and_single_addition(self):
        self.assertAlmostEqual(esci.contact_share([0, 1, 3, 0, 1]), 1.0 / 3.0)
        with self.assertRaises(ValueError):
            esci.contact_share([0, 0, 0])

        train = fixture([0]).sort_values(KEYS)
        train.loc[train.index[:2], "pctr"] = [0.0, 1.0]
        config = configuration("cat_cpu", trees=4)
        schema = fit_feature_schema(train.drop(columns="target"), config)
        learn = dataset(train, schema, training=True)
        test = dataset(train.drop(columns="target"), schema)

        q = esci.contact_share(learn.y)
        base = esci.multiclass_baseline(test, q).astype(np.float64)
        exp_b = np.exp(base)
        probs0 = exp_b / exp_b.sum(axis=1, keepdims=True)
        clipped = np.clip(test.X["pctr"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
        np.testing.assert_allclose(probs0[:, 1] + probs0[:, 2], clipped, atol=1e-6)
        np.testing.assert_allclose(probs0[:, 2] / (probs0[:, 1] + probs0[:, 2]), q, atol=1e-6)

        model, fitted_q = esci.fit_multiclass(learn, dict(config, trained_trees=4))
        self.assertAlmostEqual(fitted_q, q)
        pool = esci.multiclass_pool(test, fitted_q, labelled=False)
        pool.set_baseline(esci.multiclass_baseline(test, fitted_q))
        probs = model.predict(pool, prediction_type="Probability", ntree_end=4, task_type="CPU")
        expected = probs[:, 1] + 3.0 * probs[:, 2]
        np.testing.assert_allclose(
            esci.predict_expected(model, test, 4, fitted_q), expected, atol=1e-6
        )

    def test_cache_validation_and_guards(self):
        data = probe_data(True)
        data.X["pctr"] = np.linspace(0.05, 0.95, len(data.X))
        raw = np.linspace(0.0, 1.0, len(data.X))
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            esci.evaluate_esci_blend(data, raw, "wrong", None, {})
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            esci.evaluate_seed_blend(data, raw, "wrong", None, {})
        with self.assertRaisesRegex(ValueError, "Missing or mismatched seed 43"):
            esci.validate_cache(esci.SEED_BLEND, {}, {})
        with self.assertRaisesRegex(ValueError, "Missing or mismatched ESCI"):
            esci.validate_cache(esci.ESCI_BLEND, {}, {})

    def test_seed_and_esci_cycles(self):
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
            register("s43", "lead", comparison=esci.SEED_43)
            register("s44", "lead", comparison=esci.SEED_44)
            register("sblend", "lead", comparison=esci.SEED_BLEND)
            seed_opts = cycle.settings("seeds", "test", 3, 3, ideas=["s43", "s44", "sblend"])
            seed_state = cycle.run(db, self.paths, seed_opts)
            self.assertEqual((seed_state["attempts"], seed_state["calls"]), (3, 0))

            register("esolo", "lead", comparison=esci.ESCI_SOLO)
            register("eblend", "lead", comparison=esci.ESCI_BLEND)
            esci_opts = cycle.settings("esci", "test", 2, 2, ideas=["esolo", "eblend"])
            esci_state = cycle.run(db, self.paths, esci_opts)
            self.assertEqual((esci_state["attempts"], esci_state["calls"]), (2, 0))

            cards = {c["id"]: c["config"] for c in adaptive.compact(db)["ideas"]}
            self.assertEqual(cards["sblend"]["comparison"], esci.SEED_BLEND)
            self.assertEqual(cards["esolo"]["comparison"], esci.ESCI_SOLO)

            folder = self.paths.outputs / "research" / "runs"
            r43, r44, rsb = [read_json(folder / name / "report.json")["result"]
                             for name in ("seeds-r001", "seeds-r002", "seeds-r003")]
            self.assertEqual(r43["comparison"]["random_seed"], 43)
            self.assertEqual(r44["comparison"]["random_seed"], 44)
            self.assertEqual(rsb["comparison"]["seed_hashes"]["43"], r43["prediction_sha256"])
            self.assertEqual(rsb["comparison"]["seed_hashes"]["44"], r44["prediction_sha256"])
            self.assertEqual(rsb["comparison"]["two_seed_score"]["searches"], 3)
            self.assertEqual(rsb["comparison"]["rank_blend"]["searches"], 3)

            esolo, eblend = [read_json(folder / name / "report.json")["result"]
                             for name in ("esci-r001", "esci-r002")]
            day0 = load_train("benchmark", None, self.paths)
            self.assertEqual(esolo["comparison"]["train_rows"], len(day0))
            self.assertEqual(esolo["comparison"]["train_searches"], day0.search_id.nunique())
            self.assertEqual(esolo["prediction_sha256"], eblend["comparison"]["esci_prediction_sha256"])
            self.assertEqual(eblend["comparison"]["equal_rank"]["searches"], 3)
