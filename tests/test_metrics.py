import unittest

import pandas as pd

from avitods.metrics import evaluate


class MetricTest(unittest.TestCase):
    def test_controls(self):
        keys = pd.DataFrame({"search_id": ["a", "a", "b", "c"], "item_id": ["2", "10", "0", "1"]})
        score, values = evaluate(keys, [3, 0, 1, 0], [1] * 4)
        self.assertAlmostEqual(score, 0.815464876786, places=11)
        self.assertAlmostEqual(values["a"], 0.630929753571, places=11)
        self.assertEqual(len(values), 2)
        self.assertEqual(values["b"], 1)
        self.assertAlmostEqual(evaluate(keys[:2], [3, 1], [0, 1])[0], 0.796707580991, places=11)
        with self.assertRaisesRegex(ValueError, "No searches"):
            evaluate(keys, [0] * 4, [1] * 4)

    def test_cutoff(self):
        keys = pd.DataFrame({"search_id": ["a"] * 11, "item_id": list("abcdefghijk")})
        self.assertEqual(evaluate(keys, [0] * 10 + [1], [1] * 11)[0], 0)
