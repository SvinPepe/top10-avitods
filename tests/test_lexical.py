from math import log
import unittest

import numpy as np
import pandas as pd

from avitods.data import make_ranking_dataset
from experiments import lexical, runner


class LexicalTest(unittest.TestCase):
    def test_document_frequency_and_unknowns(self):
        items = pd.DataFrame({"item_id": list("aabbcd"), "title": [
            "A a b", "leak", "a", "other", "", None]})
        weights = lexical.fit_idf(items)
        self.assertEqual(weights, {"a": log(3/2.5), "b": log(3/1.5)})
        score = lexical.coverage("a b b zz", "b", "idf__coverage", weights)
        self.assertAlmostEqual(score, weights["b"] / sum(weights.values()))
        self.assertTrue(np.isnan(lexical.coverage("zz", "zz", "idf__coverage", weights)))
        with self.assertRaises(ValueError):
            lexical.fit_idf(items.assign(target=1))

    def test_order_and_missing(self):
        name = "bigram__coverage"
        self.assertEqual(lexical.coverage("a b c", "b c a", name), .5)
        self.assertEqual(lexical.coverage("a b", "b a", name), 0)
        self.assertTrue(np.isnan(lexical.coverage("a", "a", name)))
        for bad in [[name, name], [name, "idf__coverage", "gap__pctr", "rank__log_age"]]:
            with self.assertRaises(ValueError):
                lexical.normalize(bad)

    def test_cache_isolation(self):
        def data(idx):
            keys = pd.DataFrame(dict(search_id=["s"], item_id=["1"]), index=[idx])
            return make_ranking_dataset(keys, pd.DataFrame(dict(pctr=[.5]), index=[idx]))
        parts = dict(learn=data(3), test=data(0),
                     raw_train=pd.DataFrame(dict(query=["a b"], title=["a b"]), index=[3]),
                     val=pd.DataFrame(dict(query=["z z"], title=["z z"], target=[3])),
                     corpus=pd.DataFrame(dict(item_id=["1"], title=["a b"])))
        for name in ("idf__coverage", "bigram__coverage"):
            train, test = runner.matrices(parts, [name])
            self.assertEqual(train.feature_names, ["pctr", name])
            self.assertEqual(train.X.loc[3, name], 1)
            self.assertEqual(list(parts["test"].X), ["pctr"])
            self.assertEqual(np.isnan(test.X.loc[0, name]), name == "idf__coverage")

    def test_neighbor_top_ties_self_exclusion_and_group_boundaries(self):
        ids = sorted(map(str, range(1, 12)))
        keys = pd.DataFrame(dict(search_id=["a"]*11 + ["b"]*3 + ["c"],
                                 item_id=ids + ["1", "2", "3", "1"]))
        data = make_ranking_dataset(keys, pd.DataFrame(dict(pctr=[.5]*15)))
        text = data.X.assign(query="", title=["x"] + ["z"]*9 + ["x", "a b", "b c", None, "x"])
        def scores():
            return lexical.extend(data, text, [lexical.NEIGHBOR], {"a": 2, "b": 3}).X.iloc[:, -1]
        out = scores()
        # The tied 11th item can see the first, but not vice versa.
        np.testing.assert_allclose(out, [0]+[1]*10+[.5, .5, np.nan, np.nan])
        text.loc[10, "pctr"] = .500000001
        self.assertEqual(scores().iloc[0], 1)
        self.assertEqual(list(data.X), ["pctr"])
