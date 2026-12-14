from contextlib import redirect_stdout
from io import StringIO
import json

from avitods.config import read_json
import reproduce_submission
from tests.fixtures import TemporaryData


class ReproduceSubmissionTest(TemporaryData):
    def test_standalone_validation_and_submission(self):
        out = self.root / "release"
        with redirect_stdout(StringIO()) as buf:
            reproduce_submission.main([
                "--data-dir", str(self.root),
                "--output-dir", str(out),
                "--validate",
            ])
        report = json.loads(buf.getvalue())
        self.assertEqual([v["stage"] for v in report["validation"]], ["select", "confirm", "holdout"])
        self.assertTrue((out / "submission.csv").is_file())
        self.assertTrue((out / "submission-top10.txt").is_file())
        self.assertEqual(report["submission"]["rows"], len(self.test))
        spec = read_json(reproduce_submission.DEFAULT_CONFIG)
        self.assertEqual(spec["component"]["trees"], 160)
        self.assertTrue(spec["component"]["offset"])
        self.assertEqual(len(spec["component"]["features"]), 8)
