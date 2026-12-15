from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import pandas as pd

from avitods.config import ROOT, read_json
from avitods.data import _read
from experiments.slate_checks import summary
from rerank import peers, run
from rerank.__main__ import main
from tests.fixtures import TemporaryData


CONFIG = ROOT / "configs" / "slate-03.json"


class PeerFeaturesTest(unittest.TestCase):
    def test_only_earlier_impressions_in_matching_context(self):
        # Query A contains two alternatives. Item x had a previous impression.
        frame = pd.DataFrame({
            "search_id": list("aabcdefg"),
            "item_id": list("xyxxxxxx"),
            "day": [2, 2, 2, 2, 2, 1, 2, 2],
            "item_age_days": [5, 5, 5, 4.99, 7, 1, 3, 2],
            "query": ["q"] * 6 + ["other", "q"],
            "location_id": "here", "user_views_7d": [4] * 7 + [6],
        })
        prior = peers.prior_impressions
        actual = prior(frame)
        self.assertEqual(actual.rep_exposed.tolist(), [1, 0, 1, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(actual.rep_gap.iloc[0], np.log1p(864), places=5)
        pd.testing.assert_frame_equal(actual.iloc[:2], prior(frame.iloc[[0, 1, 3]]).iloc[:2])
        pd.testing.assert_frame_equal(actual, prior(frame.sample(frac=1, random_state=42)).sort_index())
        self.assertFalse(prior(frame.iloc[:3]).rep_gap.any())
        self.assertFalse(prior(frame.assign(query=None)).rep_exposed.any())
        with self.assertRaises(ValueError):
            prior(frame.assign(target=0))

    def test_local_idf_and_no_self_similarity(self):
        tokens = [{"сапоги", "12345"}, {"сапоги", "12346"}, {"сапоги"}]
        x = peers.lexical(tokens[0], tokens)
        self.assertGreater(x["prefix_bm"][0], 0)
        self.assertEqual(x["prefix_bm"][1], 0)
        self.assertEqual(peers.consonants("кит"), peers.consonants("kit"))
        self.assertEqual(peers.prefix("12345"), "12345")
        self.assertTrue(np.isfinite(peers.similarity([set()])).all())
        sim = peers.similarity(tokens)
        np.testing.assert_array_equal(sim.diagonal(), np.zeros(3))
        np.testing.assert_array_equal(sim.T, sim)
        self.assertGreater(sim[0, 2], sim[0, 1])

    def test_peer_summary_uses_immediate_predecessor(self):
        frame = pd.DataFrame({"day": [2, 3, 4], "slate-02": [.1, .3, .1],
                              "ensemble": [.2, .2, .3]})
        groups = pd.DataFrame({"day": ["2", "3", "4"], "query": ["a2", "b", "c"],
                               "user_history_present": ["1", "1", "0"]})
        self.assertAlmostEqual(summary(frame, groups)["cold"]["delta"], .2)


class PeerPipelineTest(TemporaryData):
    def test_paired_control_and_no_future_information(self):
        train = _read(self.root / "train.csv.gz", [0], True)
        raw = _read(self.root / "train.csv.gz", [2], True).drop(columns="target")
        # Reuse items in a later search on the same date.
        future = raw.query("search_id == '02-2'").copy()
        future.search_id = "z"
        future.item_age_days += 1
        future.price *= 1e4
        future.title = "another"
        peer = run.train_models(train, read_json(CONFIG), compare=True)
        baseline = run.train_models(train, read_json(run.CONFIG), compare=False)
        expected = run.predict_models(raw, baseline)
        actual = run.predict_models(raw, peer)
        np.testing.assert_array_equal(expected["ensemble"], actual["slate-02"])
        more = run.predict_models(pd.concat([raw, future], ignore_index=True), peer)
        np.testing.assert_allclose(actual["ensemble"], more["ensemble"][:len(raw)], atol=1e-6)
        self.assertTrue(np.isfinite(actual["ensemble"]).all())
        with self.assertRaises(ValueError):
            run.predict_models(raw.assign(target=3), peer)

    def test_end_to_end(self):
        output = self.root / "peers"
        with redirect_stdout(StringIO()):
            main(["all", "--config", str(CONFIG), "--data-dir", str(self.root),
                  "--output-dir", str(output), "--stages", "select"])
        report = read_json(output / "select.json")
        self.assertEqual(report["control"], "slate-02")
        self.assertEqual(report["metrics"]["slate-02"]["vs_control"]["delta"], 0)
        self.assertEqual(read_json(output / "pack.json")["rows"], len(self.test))
