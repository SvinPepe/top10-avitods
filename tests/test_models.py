import json

import numpy as np

from avitods.config import KEYS
from avitods.features import dataset, fit_feature_schema
from avitods.metrics import evaluate
from avitods.models import lightgbm
from avitods.submission import pack_and_verify, write_csv
from tests.fixtures import TemporaryData, fixture


class ModelTest(TemporaryData):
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
