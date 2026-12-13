import unittest

import numpy as np
import pandas as pd

from experiments import formulas


class FormulaTest(unittest.TestCase):
    def test_closed_language(self):
        for name in ["rank__target", "gap__day", "rank__search_id", "rank__item_id",
                     "mul__pctr__target", "diff__pctr", "rank__rank__log_price",
                     "eval(x)", "mul__pctr__pctr", None]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                formulas.normalize([name])
        for names in [["mul__pctr__log_price", "mul__log_price__pctr"],
                      ["rank__" + k for k in formulas.BASE[:4]]]:
            with self.assertRaises(ValueError):
                formulas.normalize(names)

    def test_group_isolation_and_missing(self):
        x = pd.DataFrame(dict(pctr=[0, 1, 1, 10, np.nan], log_price=[3]*5))
        groups = pd.Series(["a", "a", "a", "b", "b"])
        extra = pd.DataFrame(dict(robust_price=[2]*5))
        cols = ["rank__pctr", "gap__pctr", "mul__robust_price__pctr"]
        out = formulas.build(x, groups, extra, cols)
        np.testing.assert_allclose(out.rank__pctr, [1/3, 5/6, 5/6, 1, np.nan])
        np.testing.assert_allclose(out.gap__pctr, [1, 0, 0, 0, np.nan])
        np.testing.assert_allclose(out.mul__pctr__robust_price, [0, 2, 2, 20, np.nan])
        self.assertNotIn("robust_price", out)
        diff = formulas.build(x, groups, None, ["diff__pctr__log_price"])
        np.testing.assert_allclose(diff.iloc[:, 0], [-3, -2, -2, 7, np.nan])
        with self.assertRaises(ValueError):
            formulas.build(x, groups[::-1], extra, cols)
