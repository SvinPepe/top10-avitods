from avitods.submission import build_submission
from tests.fixtures import TemporaryData


class SubmissionTest(TemporaryData):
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
