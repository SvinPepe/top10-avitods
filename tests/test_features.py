import unittest

import numpy as np
import pandas as pd

from avitods.features import UNKNOWN, build_features, dataset, fit_feature_schema
from tests.fixtures import fixture


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.train = fixture([0]).sort_values(["search_id", "item_id"])
        self.rows = self.train.drop(columns="target")
        self.schema = fit_feature_schema(self.rows, {"blocks": "ABC"})

    def test_schema(self):
        ds = dataset(self.train, self.schema, training=True)
        self.assertEqual(ds.group_sizes.tolist(), [12, 12])
        self.assertFalse(set(ds.feature_names) & {"target", "day", "item_id", "search_id"})
        with self.assertRaises(ValueError):
            build_features(self.train, self.schema)
        X = build_features(self.rows, self.schema)
        self.assertEqual(len(X), len(self.train))
        self.assertEqual(X.iloc[0].pctr_z, 0)
        self.assertTrue(X.iloc[0].title_missing)
        self.assertEqual(X.loc[2].jaccard, 1)
        self.assertEqual(X.loc[2].title_length, 2)
        self.assertTrue(X.loc[2].title_hidden)
        self.assertTrue(X.loc[2].numeric_match)
        self.assertTrue(all(t == np.float32 for t in X.select_dtypes("number").dtypes))
        pd.testing.assert_frame_equal(X, dataset(self.train.assign(target=0), self.schema).X)

    def test_category(self):
        rows = self.rows.copy()
        rows.loc[0, "category"] = "new"
        rows.loc[1, "category"] = None
        X = build_features(rows, self.schema)
        self.assertEqual(X.loc[0, "category"], UNKNOWN)
        self.assertTrue(pd.isna(X.loc[1, "category"]))
        pd.testing.assert_frame_equal(X, build_features(rows.iloc[::-1], self.schema).loc[X.index])
        with self.assertRaises(ValueError):
            build_features(rows.assign(category=UNKNOWN), self.schema)
