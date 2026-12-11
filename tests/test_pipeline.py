from avitods.config import KEYS
from avitods.data import load_test
from avitods.pipeline import baseline
from avitods.submission import pack_and_verify, write_csv
from tests.fixtures import TemporaryData


class PipelineTest(TemporaryData):
    def test_baseline(self):
        self.assertEqual(baseline(self.paths)["searches"], 3)
        test = load_test(self.paths)
        path = self.root / "submission.csv"
        write_csv(path, test[KEYS].assign(score=test.pctr), self.paths)
        self.assertEqual(pack_and_verify(path, self.paths)["positions"], 155)
