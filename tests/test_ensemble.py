import unittest

import numpy as np
import pandas as pd

from avitods.config import KEYS
from avitods.metrics import ranked
from avitods.models import configuration
from avitods.models.ensemble import blend_predictions, choose, ensembles
from avitods.submission import pack_and_verify, read_csv, unpack, write_csv
from tests.fixtures import TemporaryData


def candidate(name, kind, scores, trees=25):
    config = dict(configuration(kind, trees=trees), id=name)
    return dict(spec=dict(id=name, components=[config], weights=[1]), values=pd.Series(scores))


class SelectionTest(unittest.TestCase):
    def test_ties(self):
        simple = candidate("E1", "lgb", [0.5, 0.5])
        other = candidate("E3", "lgb", [0.5, 1], 50)
        for rows in ([simple, other], [other, simple]):
            self.assertIs(choose(rows), simple)
        other["values"] = pd.Series([1, 1])
        self.assertIs(choose([simple, other]), other)
        other["values"] = pd.Series([0.5, 0.5], index=[2, 3])
        with self.assertRaises(ValueError):
            choose([simple, other])
        with self.assertRaises(ValueError):
            choose([candidate("E1", "lgb", [0.5])])

    def test_missing_device(self):
        rows = [candidate("E1", "lgb", [1, 1]), candidate("E11", "cat_cpu", [1, 1])]
        [(spec, parts)] = ensembles(rows)
        self.assertEqual((spec["id"], spec["weights"]), ("E12", [1, 1]))
        self.assertEqual(parts, rows)


class BlendTest(TemporaryData):
    def test_e8(self):
        a = pd.DataFrame({"search_id": ["x"] * 6, "item_id": ["10", "2", "3", "4", "5", "6"],
                          "score": [6, 5, 4, 3, 2, 1]})
        b = a.assign(score=[2, 3, 6, 5, 4, 1])
        scores = blend_predictions([a, b.iloc[::-1]], [1, 1])
        self.assertEqual(scores.score.dtype, np.int64)
        self.assertEqual(scores.score.tolist()[:2], [-12, -12])
        tied = blend_predictions([a.assign(score=1)], [1])
        self.assertTrue(tied.score.eq(-7).all())
        a[KEYS].to_csv(self.root / "test.csv.gz", index=False)
        a.to_csv(self.root / "sample_submission.csv", index=False)
        path = self.root / "submission.csv"
        write_csv(path, scores, self.paths)
        for frame in (scores, read_csv(path)):
            order = ranked(frame[KEYS], frame.score).item_id.tolist()
            self.assertLess(order.index("10"), order.index("2"))
        pack_and_verify(path, self.paths)
        _, result = unpack(self.root / "submission-top10.txt")
        self.assertLess(result.index(0), result.index(1))
        for invalid in (b.iloc[:-1], b.assign(score=np.inf), b.assign(item_id="1")):
            with self.assertRaises(ValueError):
                blend_predictions([a, invalid], [1, 1])
