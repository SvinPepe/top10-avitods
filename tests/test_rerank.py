from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import pandas as pd

from avitods.config import KEYS, read_json
from avitods.data import _read
from avitods.metrics import evaluate
from avitods.submission import read_csv, unpack
from rerank import context, model, run
from rerank.__main__ import main
from tests.fixtures import TemporaryData


class RankingMath(unittest.TestCase):
    def test_weights_preserve_linear_gain_and_cutoff(self):
        y = [0, 1, 3] + [1] * 11 + [0]
        result = model.normalized_gain(y, [3, 11, 1])
        np.testing.assert_allclose(result[:3], np.array([0, 1, 3]) / (3 + 1 / np.log2(3)))
        np.testing.assert_allclose(result[3:-1], 1 / sum(1 / np.log2(np.arange(2, 12))))
        self.assertEqual(result[-1], 0)
        with self.assertRaises(ValueError):
            model.normalized_gain([0, 2], [2])

    def test_age_gap_is_within_search_and_permutation_equivariant(self):
        age = pd.Series([100, 102, 99, 100, 100, 100])
        group = np.array([0, 0, 0, 1, 1, 2])
        actual = context.nearest_age_gap(age, group)
        np.testing.assert_array_equal(actual, 86400 * np.array([1, 2, 1, 0, 0, 7]))
        order = [2, 0, 1, 4, 3, 5]
        np.testing.assert_array_equal(
            context.nearest_age_gap(age.iloc[order], group[order]), actual[order])

    def test_neighbors_exclude_self_and_handle_missing_text(self):
        raw = pd.DataFrame({"query": ["Ёж 42", "Ёж 42", "Ёж 42", ""],
                            "title": ["еж 42", "еж 42", "другое", None],
                            "price": [100, 500, 80, 0], "pctr": [0.1, 0.5, 0.2, 0]})
        x = context.neighbors(raw, np.array([3, 1]))
        self.assertGreater(x.gram_pctr.iloc[0], 1)
        self.assertLess(x.gram_pctr.iloc[1], 1)
        self.assertEqual(x.gram_pctr.iloc[2], 1)
        self.assertEqual(x.word_pctr.iloc[3], 1)
        self.assertEqual(x.gram_cos.iloc[3], 0)
        self.assertEqual(context.tokenize("[скрыто] ЁЖ42"), ("еж", "42"))
        with self.assertRaises(ValueError):
            context.neighbors(raw.assign(target=0), [3, 1])

    def test_bootstrap_alignment(self):
        a = pd.Series([1, 0.5], index=["a", "b"])
        b = a - 0.25
        self.assertEqual(run.paired(a, b)["ci95"], [0.25, 0.25])
        with self.assertRaises(ValueError):
            run.paired(a, b[::-1])


class TemporalRankingTest(TemporaryData):
    def test_isolation_from_other_groups_and_labels(self):
        spec = read_json(run.CONFIG)
        train = _read(self.root / "train.csv.gz", [0], True)
        valid = _read(self.root / "train.csv.gz", [2], True)
        fitted = run.train_models(train, spec, compare=False)
        raw = valid.drop(columns="target")
        control = run.predict_models(raw, fitted)["ensemble"]
        modified = raw.copy()
        mask = raw.search_id == "02-2"
        modified.loc[~mask, "title"] = "another title"
        modified.loc[~mask, "price"] = 1_000_000
        modified.loc[~mask, "pctr"] = 0
        actual = run.predict_models(modified, fitted)["ensemble"]
        np.testing.assert_array_equal(control[mask], actual[mask])
        with self.assertRaises(ValueError):
            run.predict_models(valid, fitted)
        flipped = valid.assign(target=np.where(valid.target == 0, 3, 0))
        prediction = run.predict_models(flipped.drop(columns="target"), fitted)["ensemble"]
        np.testing.assert_array_equal(control, prediction)

    def test_independent_model_path(self):
        spec = read_json(run.ROOT / "configs" / "slate-01.json")
        train = _read(self.root / "train.csv.gz", [0], True)
        valid = _read(self.root / "train.csv.gz", [2], True)
        preds = run.predict_models(valid.drop(columns="target"),
                                   run.train_models(train, spec, compare=False))
        np.testing.assert_allclose(preds["ensemble"],
                                   (preds["conditional_logit"] + preds["query_softmax"]) / 2,
                                   atol=1e-6)
        self.assertTrue(np.isfinite(evaluate(valid[KEYS], valid.target, preds["ensemble"])[0]))

    def test_end_to_end_and_no_overwrite(self):
        out = self.root / "new-run"
        args = ["all", "--data-dir", str(self.root), "--output-dir", str(out)]
        with redirect_stdout(StringIO()):
            main(args)
        report = read_json(out / "summary.json")
        self.assertEqual(report["all"]["days"], [2, 3, 4])
        self.assertEqual(report["later"]["days"], [3, 4])
        self.assertEqual(read_json(out / "pack.json")["rows"], len(self.test))
        self.assertTrue(unpack(out / "submission-top10.txt")[1])
        template = read_csv(self.root / "sample_submission.csv")
        pd.testing.assert_frame_equal(read_csv(out / "submission.csv")[KEYS], template[KEYS])
        self.assertEqual(read_json(out / "manifest.json")["config"], read_json(run.CONFIG))
        with self.assertRaises(FileExistsError):
            main(args)
