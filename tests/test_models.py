import json

import numpy as np

from avitods.config import KEYS
from avitods.features import dataset, fit_feature_schema
from avitods.metrics import evaluate
from avitods.models import catboost, lightgbm, xgboost
from avitods.pipeline import doctor, probe_data
from avitods.submission import pack_and_verify, write_csv
from tests.fixtures import TemporaryData, fixture


class ModelTest(TemporaryData):
    def test_grouped_matrices(self):
        ds = probe_data(True)
        cat = catboost.matrix(ds)
        self.assertEqual(cat.get_cat_feature_indices(), [1])
        self.assertEqual(len(set(cat.get_group_id_hash())), len(ds.group_sizes))
        np.testing.assert_array_equal(cat.get_label(), ds.y)
        for quantile in (False, True):
            matrix = xgboost.matrix(ds, quantile)
            np.testing.assert_array_equal(np.diff(matrix.get_uint_info("group_ptr")), ds.group_sizes)
            np.testing.assert_array_equal(matrix.get_label(), ds.y)
            self.assertEqual(matrix.feature_types[1], "c")
        self.assertFalse(xgboost.PARAMS["ndcg_exp_gain"])
        self.assertEqual(lightgbm.PARAMS["label_gain"], list(range(4)))
        self.assertIn("dcg_type=Base", catboost.CPU["loss_function"])

    def test_doctor(self):
        report = doctor()
        self.assertEqual(set(report["available"]) | set(report["excluded"]),
                         {"lgb", "cat_cpu", "cat_gpu", "xgb"})
        for kind, result in report["available"].items():
            self.assertEqual(result["train"], "gpu" if kind in ("cat_gpu", "xgb") else "cpu")
            self.assertEqual(result["predict"], "cpu")
            self.assertTrue(result["reload"])

    def test_lightgbm(self):
        train = fixture([0], groups=80).sort_values(KEYS)
        schema = fit_feature_schema(train.drop(columns="target"), {"blocks": "ABC"})
        path = self.root / "schema.json"
        path.write_text(json.dumps(schema))
        ds = dataset(train, schema, training=True)
        model = lightgbm.train_model(ds, {"trees": 5, "params": lightgbm.PARAMS})
        self.assertEqual(model.num_trees(), 5)
        val = self.train[self.train.day == 2].sort_values(KEYS)
        pred = lightgbm.predict(model, dataset(val, schema), 3)
        self.assertGreater(evaluate(val[KEYS], val.target, pred)[0], 0)
        test = self.test.sort_values(KEYS).assign(category="new")
        before = lightgbm.predict(model, dataset(test, schema), 5)
        path_model = self.root / "model.txt"
        lightgbm.save_model(model, path_model)
        restored = lightgbm.load_model(path_model)
        ds = dataset(test, json.loads(path.read_text()))
        self.assertTrue(lightgbm.matrix(ds).category.eq(-1).all())
        after = lightgbm.predict(restored, ds, 5)
        np.testing.assert_array_equal(before, after)
        path = self.root / "submission.csv"
        write_csv(path, ds.keys.assign(score=after), self.paths)
        self.assertEqual(pack_and_verify(path, self.paths)["positions"], 155)
