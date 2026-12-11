from unittest.mock import patch

from avitods import pipeline
from avitods.config import KEYS, inputs, read_json, save_json
from avitods.data import load_test, load_train
from avitods.pipeline import baseline
from avitods.submission import pack_and_verify, write_csv
from tests.fixtures import TemporaryData, fixture


class PipelineTest(TemporaryData):
    def test_baseline(self):
        self.assertEqual(baseline(self.paths)["searches"], 3)
        test = load_test(self.paths)
        path = self.root / "submission.csv"
        write_csv(path, test[KEYS].assign(score=test.pctr), self.paths)
        self.assertEqual(pack_and_verify(path, self.paths)["positions"], 155)


class WorkflowTest(TemporaryData):
    def setUp(self):
        super().setUp()
        self.train = fixture(range(5), groups=65)
        self.write_train()
        self.bench()
        limits = patch.object(pipeline, "STATES", (2, 4))
        limits.start()
        self.addCleanup(limits.stop)

    def write_train(self):
        self.train.to_csv(self.root / "train.csv.gz", index=False)

    def bench(self):
        record = dict(available={"lgb": {}}, inputs=inputs(self.paths),
                      quantile=False, excluded={})
        save_json(self.paths.file("benchmark"), record)

    def test_all_stages(self):
        for stage in ("confirm", "holdout", "reproduce", "train", "select_bad"):
            with self.assertRaises(PermissionError):
                load_train(stage, "a", self.paths)
        selected = pipeline.select("a", self.paths)
        self.assertEqual(len(selected["candidates"]), 6)
        self.assertEqual(len(selected["history"]), 2)
        with self.assertRaises(PermissionError):
            pipeline.validate("holdout", "a", self.paths)
        confirmed = pipeline.validate("confirm", "a", self.paths)
        self.assertEqual(confirmed["solution_id"], selected["solution_id"])
        self.assertEqual(len(confirmed["repeats"]), 1)
        with self.assertRaises(PermissionError):
            pipeline.train("a", self.paths)
        original = pipeline.validate("holdout", "a", self.paths)
        self.assertTrue(original["passed"])
        with patch("avitods.data._read", side_effect=AssertionError):
            self.assertEqual(pipeline.validate("holdout", "a", self.paths)["official"],
                             original["official"])
        with self.assertRaises(PermissionError):
            load_train("holdout", "a", self.paths)
        with self.assertRaises(PermissionError):
            pipeline.train("a", self.paths)
        control = pipeline.validate("reproduce", "a", self.paths)
        self.assertTrue(control["passed"])
        with patch("avitods.data._read", side_effect=AssertionError):
            self.assertEqual(pipeline.validate("reproduce", "a", self.paths)["difference"], 0)
        pipeline.train("a", self.paths)
        for _ in range(2):
            self.assertEqual(pipeline.predict("a", self.paths)["rows"], len(self.test))
            self.assertEqual(pipeline.pack("a", self.paths)["packed"]["positions"], 155)
        # A new run cannot use a completed global reservation, even for the same model.
        save_json(self.paths.file("select", "b"), dict(selected, run_id="b"))
        save_json(self.paths.file("confirm", "b"), dict(confirmed, run_id="b"))
        with self.assertRaises(PermissionError):
            pipeline.validate("holdout", "b", self.paths)
        broken = dict(control, passed=False)
        save_json(self.paths.file("reproduce"), broken)
        with self.assertRaises(PermissionError):
            pipeline.train("a", self.paths)

    def test_interrupted_and_other_run(self):
        pipeline.select("one", self.paths)
        pipeline.validate("confirm", "one", self.paths)
        with patch("avitods.data._read", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                pipeline.validate("holdout", "one", self.paths)
        pipeline.select("two", self.paths)
        pipeline.validate("confirm", "two", self.paths)
        for run in ("one", "two"):
            with self.assertRaisesRegex(PermissionError, "interrupted"):
                pipeline.validate("holdout", run, self.paths)

    def test_isolation_and_tamper(self):
        original = pipeline.select("one", self.paths)
        day3 = pipeline.validate("confirm", "one", self.paths)
        path = self.paths.file("select", "one")
        altered = read_json(path)
        altered["solution"]["weights"] = [2]
        save_json(path, altered)
        with self.assertRaises(PermissionError):
            load_train("holdout", "one", self.paths)
        save_json(path, original)
        self.train.loc[self.train.day == 4, "target"] = 0
        self.write_train()
        with self.assertRaisesRegex(PermissionError, "Changed input"):
            load_train("holdout", "one", self.paths)
        self.bench()
        new = pipeline.select("two", self.paths)
        confirmed = pipeline.validate("confirm", "two", self.paths)
        self.assertEqual(original["solution"]["components"], new["solution"]["components"])
        self.assertEqual(original["schemas"], new["schemas"])
        for a, b in ((original, new), (day3, confirmed)):
            for field in ("ndcg", "prediction_sha256"):
                self.assertEqual(a["official"][field], b["official"][field])

    def test_budget(self):
        checks = {"available": dict.fromkeys(pipeline.CONFIGS, {}), "excluded": {}}
        with patch.object(pipeline, "doctor", return_value=checks), patch.object(
            pipeline, "fit", return_value=(None, {"fit_seconds": 1, "peak_mib": 10})
        ) as fit:
            report = pipeline.benchmark(self.paths)
        self.assertEqual(fit.call_count, 2 + 6 * 4)
        self.assertEqual(len(report["timings"]), 6)
        self.assertEqual(report["stress"]["xgb"]["rows"], 5 * int(self.train.day.eq(0).sum()))
        self.assertEqual(report["timings"]["xgb_cpu"]["config"]["params"]["device"], "cpu")

    def test_tolerance(self):
        for high, allowed in ((0.501, True), (0.50101, False)):
            repeats = [{"ndcg": n} for n in (0.5, high, 0.5002)]
            result = pipeline.finish_evaluation("confirm", repeats, None)
            self.assertEqual(result["passed"], allowed)
            self.assertEqual(result["official"], repeats[0])
            control = pipeline.finish_evaluation("reproduce", repeats[:1], high)
            self.assertEqual(control["passed"], allowed)

    def test_native_selection(self):
        # Keep all native algorithm and device settings, only shorten the synthetic fits.
        native_fit = pipeline.fit

        def short(train, config):
            return native_fit(train, dict(config, trees=4))

        with patch.object(pipeline, "fit", side_effect=short):
            bench = pipeline.benchmark(self.paths)
            result = pipeline.select("native", self.paths)
        ids = {r["spec"]["id"] for r in result["candidates"]}
        expected = {name for name, (kind, _) in pipeline.EXPERIMENTS.items()
                    if kind in bench["available"]}
        if "xgb" in bench["available"]:
            expected.update({"E7", "E8", "E9", "E13", "E14"})
        self.assertTrue(expected | {"E12"} <= ids)
        self.assertLessEqual(len(result["candidates"]), 10 * 2 + 6)
        self.assertTrue(result["similarity"])

    def test_gpu_confirmation_guard(self):
        selected = pipeline.select("gpu", self.paths)
        selected["solution"]["components"][0]["device"] = "gpu"
        selected["solution_id"] = pipeline.digest(selected["solution"])
        save_json(self.paths.file("select", "gpu"), selected)
        repeats = [dict(ndcg=x, delta=0.1) for x in (0.6, 0.61, 0.605)]
        with patch.object(pipeline, "verify_machine"), patch.object(
            pipeline, "evaluate_solution", side_effect=repeats
        ) as evaluate:
            report = pipeline.validate("confirm", "gpu", self.paths)
        self.assertEqual(evaluate.call_count, 3)
        self.assertEqual(report["official"], repeats[0])
        self.assertFalse(report["passed"])
        with self.assertRaises(PermissionError):
            pipeline.validate("holdout", "gpu", self.paths)
