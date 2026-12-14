import unittest

import pandas as pd

from experiments.slate_checks import query_interval, summary


class ClusterCheckTest(unittest.TestCase):
    def test_resamples_clusters_without_changing_search_weights(self):
        diff = pd.Series([1.0, 0, 0, 0])
        query = pd.Series(["a", "a", "a", "a"])
        check = query_interval(diff, query)
        self.assertEqual(check, {"clusters": 1, "max_size": 4, "ci95": [0.25, 0.25]})
        with self.assertRaises(ValueError):
            query_interval(diff, query[::-1])

    def test_slices(self):
        frame = pd.DataFrame({
            "day": [2, 3, 4], "formula-leader-04": [0.0, 0.25, 0.5],
            "ensemble": [0.25, 0.5, 0.25]})
        groups = pd.DataFrame({"day": ["2", "3", "4"], "query": ["еж 3", "еж", "еж"],
                               "user_history_present": ["0", "1", "1"]})
        result = summary(frame, groups)
        self.assertEqual(result["by_query"]["clusters"], 2)
        self.assertEqual(result["with_history"], {"n": 2, "delta": 0.0})
        self.assertEqual(result["cold"], {"n": 1, "delta": 0.25})
        self.assertEqual(result["digits"], {"n": 1, "delta": 0.25})
        with self.assertRaises(ValueError):
            summary(frame, groups.iloc[::-1])
