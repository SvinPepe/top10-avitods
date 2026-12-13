import unittest

import numpy as np
import pandas as pd

from avitods.metrics import evaluate, slices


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

    def test_slices_mixed_missing_history(self):
        frame = pd.DataFrame({
            "search_id": ["s0", "s0", "s1", "s1", "s2", "s2", "s3", "s3"],
            "target": [0, 1, 0, 3, 1, 0, 0, 1],
            "user_history_present": [0.0, 0.0, 1.0, 1.0, 1.0, np.nan, np.nan, np.nan],
        })
        masks = slices(frame, pd.Index(["s0", "s1", "s2", "s3"], name="search_id"))
        self.assertEqual(masks["history_0"].to_dict(), {"s0": True, "s1": False, "s2": False, "s3": False})
        self.assertEqual(masks["history_1"].to_dict(), {"s0": False, "s1": True, "s2": False, "s3": False})
        self.assertEqual(masks["history_unknown"].to_dict(), {"s0": False, "s1": False, "s2": True, "s3": True})

        conflict = frame.copy()
        conflict.loc[0, "user_history_present"] = 1.0
        with self.assertRaisesRegex(ValueError, "Inconsistent history flag"):
            slices(conflict, pd.Index(["s0", "s1", "s2", "s3"], name="search_id"))
