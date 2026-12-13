import unittest

from experiments.stability import replay


class StabilityTest(unittest.TestCase):
    def test_constant_gain_reproduces_on_both_halves(self):
        scores = [[0, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 1]]
        result = replay(scores, ["control", "candidate"], 0)
        self.assertEqual(result["selected_counts"], {"candidate": 200})
        self.assertEqual(result["mean_other_half_delta"], 0.25)
        self.assertEqual(result["mean_selection_delta"], 0.25)

    def test_selection_and_evaluation_use_disjoint_searches(self):
        scores = [[0.5, 1, 0], [0.5, 0, 1]]
        result = replay(scores, ["control", "first", "second"], 0)
        self.assertEqual(result["mean_selection_delta"], 0.5)
        self.assertEqual(result["mean_other_half_delta"], -0.5)
        self.assertEqual(result["other_half_positive_fraction"], 0)
        self.assertEqual(result, replay(scores, ["control", "first", "second"], 0))
