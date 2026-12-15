import unittest

import numpy as np
import pandas as pd

from experiments.vocabulary import correction, matrix, terms


class PrefixTest(unittest.TestCase):
    def test_terms_and_hidden_text(self):
        self.assertEqual(terms("ВЕЛОСИПЕД", "велосипед горный 100 [скрыто]"),
                         ["!горн", "велос", "горны"])
        self.assertEqual(terms("еж", "Ёж 42"), [])

    def test_training_frequency_and_unknowns(self):
        rows = pd.DataFrame({"query": [""] * 41, "title": ["платье платье"] * 40 + ["юбка"]})
        x, vocab = matrix(rows)
        self.assertEqual(x.shape, (41, 2))
        self.assertEqual(x[0].sum(), 2)
        val = pd.DataFrame({"query": [""] * 50, "title": ["юбка"] * 50})
        new, _ = matrix(val, vocab)
        self.assertEqual(new.nnz, 0)
        with self.assertRaises(ValueError):
            matrix(rows.assign(target=1))

    def test_gradient_direction_and_null_vocabulary(self):
        rows = pd.DataFrame({"query": [""] * 80, "title": ["платье", "юбка"] * 40})
        x, _ = matrix(rows)
        gain = np.tile([1., 0.], 40)
        sizes = np.full(40, 2)
        effect = x @ correction(x, gain, sizes, np.zeros(80))
        self.assertGreater(effect[0], effect[1])
        self.assertEqual(len(correction(x[:, :0], gain, sizes, np.zeros(80))), 0)
