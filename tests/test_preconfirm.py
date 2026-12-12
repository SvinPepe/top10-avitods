import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from avitods.config import KEYS, read_json, save_json, sha
from avitods.features import dataset, fit_feature_schema
from avitods.models import catboost, configuration
from avitods.data import load_train
from avitods.pipeline import score_hash
from avitods.metrics import diagnostics, evaluate
from experiments import preconfirm as study
from tests.fixtures import TemporaryData, fixture


class HypothesisTests(unittest.TestCase):
    def test_phrase_and_numbers(self):
        self.assertEqual(study.match("Ёж-12", "еж 12 [скрыто]"), (1, 1, True, True, 1, False))
        self.assertTrue(study.match("A52", "A51")[5])
        self.assertFalse(study.match("12", "112")[2])
        self.assertFalse(study.match("", "")[2])

    def test_isolation(self):
        raw = fixture([0]).drop(columns="target")
        first = raw.search_id.iloc[0]
        raw.loc[0, ["price", "query", "title"]] = [0, None, None]
        x = study.extra_features(raw)
        self.assertTrue(pd.isna(x.nearby_share.iloc[0]))
        self.assertFalse(np.isinf(x).any().any())
        with self.assertRaises(ValueError):
            study.extra_features(raw.assign(target=0))
        raw.loc[0, ["price", "query"]] = [1000, "changed"]
        y = study.extra_features(raw.iloc[::-1]).loc[raw.index]
        other = raw.search_id.ne(first)
        pd.testing.assert_frame_equal(x.loc[other], y.loc[other])
        self.assertTrue(x.loc[other, "nearby_share"].between(0, 1).all())

    def test_correction_once(self):
        train = fixture([0]).sort_values(KEYS)
        train.loc[train.index[:2], "pctr"] = [0, 1]
        config = configuration("cat_cpu", trees=4)
        schema = fit_feature_schema(train.drop(columns="target"), config)
        learn = dataset(train, schema, training=True)
        test = dataset(train.drop(columns="target"), schema)
        model = study.train_model(learn, config, "H4")
        offset = study.initial_score(test)
        self.assertTrue(np.isfinite(offset).all())
        pool = catboost.matrix(test)
        pool.set_baseline(offset)
        expected = model.predict(pool, task_type="CPU")
        np.testing.assert_allclose(study.predict(model, test, 4, "H4"), expected, atol=1e-6)

    def test_paired_comparison(self):
        x = pd.Series([0.0, 0.5, 0.25])
        self.assertEqual(study.paired(x, x)["adjusted"], [0, 0])
        with self.assertRaises(ValueError):
            study.paired(x, x[::-1])
        scores = {name: x.copy() for name in study.COLUMNS}
        scores["H1"] += 0.25
        scores["H3"] += 0.25
        rows = {k: dict(paired=study.paired(v, x), contact_recall=0.5, ndcg=v.mean())
                for k, v in scores.items()}
        self.assertEqual(study.recommend(rows, scores), "H1")
        rows["H1"]["contact_recall"] = rows["H3"]["contact_recall"] = 0.4
        self.assertEqual(study.recommend(rows, scores), "E11")


class SyntheticStudy(TemporaryData):
    def setUp(self):
        super().setUp()
        # Only the synthetic control fixture and benchmark are injected.
        from avitods.config import digest, inputs
        from avitods.pipeline import environment
        save_json(self.paths.file("benchmark"), dict(inputs=inputs(self.paths), available=["cat_cpu"]))
        config = dict(configuration("cat_cpu", trees=200), id="E11")
        train = load_train("benchmark", None, self.paths)
        val = load_train("baseline", None, self.paths)
        schema = fit_feature_schema(train.drop(columns="target"), config)
        a, b = dataset(train, schema, training=True), dataset(val, schema)
        model = catboost.train_model(a, dict(config, trees=300))
        scores = catboost.predict(model, b, 200)
        base = evaluate(b.keys, val.target, val.pctr)[1]
        values = evaluate(b.keys, val.target, scores)[1]
        official = diagnostics(val, scores, values, base, {})
        original = self.paths.file("select", study.PARENT)
        solution = dict(components=[config], inputs=inputs(self.paths))
        save_json(original, dict(stage="select", run_id=study.PARENT, passed=True,
                                 solution=solution, solution_id=digest(solution),
                                 environment=environment(), schemas={"ABC": schema},
                                 official=dict(official, prediction_sha256=score_hash(scores))))


class ProtocolTest(SyntheticStudy):
    def test_study(self):
        run = "preconfirm-synthetic"
        original = self.paths.file("select", study.PARENT)
        before = sha(original)
        with patch.object(study, "load_train", wraps=load_train) as loader:
            study.run(run, self.paths)
            loader.assert_called_once_with("select", run, self.paths)
        self.assertEqual(sha(original), before)
        self.assertFalse(self.paths.file("holdout").exists())
        self.assertFalse(self.paths.file("select", run).exists())
        report = read_json(self.paths.file("comparison", run))
        self.assertTrue(report["complete"])
        self.assertEqual(set(report["results"]), set(study.COLUMNS))
        with self.assertRaises(FileExistsError):
            study.run(run, self.paths)
