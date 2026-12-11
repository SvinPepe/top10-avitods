import numpy as np

from avitods.submission import build_submission, read_csv, write_csv
from tests.fixtures import TemporaryData


class SubmissionTest(TemporaryData):
    def test_float32_round_trip(self):
        path = self.root / "xgb.csv"
        scores = np.random.default_rng(42).random(len(self.template), dtype=np.float32)
        scores[1] = np.nextafter(scores[0], np.float32(1))
        write_csv(path, self.template.assign(score=scores), self.paths)
        np.testing.assert_array_equal(read_csv(path).score, scores)

    def test_invalid(self):
        base = self.template
        variants = [base.assign(extra=1), base.iloc[:-1]]
        for col, value in [("item_id", ""), ("item_id", "new"), ("score", "bad"),
                           ("score", float("nan")), ("score", float("inf"))]:
            frame = base.astype({"score": object})
            frame.loc[0, col] = value
            variants.append(frame)
        dup = base.copy()
        dup.iloc[0] = dup.iloc[1]
        variants.append(dup)
        for frame in variants:
            with self.assertRaises(ValueError):
                build_submission(base, frame)
