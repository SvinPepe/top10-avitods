from avitods.data import load_train, make_split
from tests.fixtures import TemporaryData


class TimeTest(TemporaryData):
    def test_slices(self):
        for stage, day in [("benchmark", 0), ("baseline", 2)]:
            self.assertEqual(set(load_train(stage, None, self.paths).day), {day})
        for stage, day in [("select", 2), ("confirm", 3), ("holdout", 4)]:
            a, b = make_split(self.train[self.train.day != day - 1].query("day <= @day"), stage)
            self.assertEqual(set(a.day), set(range(day - 1)))
            self.assertEqual(set(b.day), {day})
            self.assertTrue(set(a.search_id).isdisjoint(b.search_id))
        with self.assertRaises(PermissionError):
            load_train("holdout", "fake", self.paths)

    def test_closed_labels_are_not_parsed(self):
        frame = self.train.astype({"target": object, "price": object})
        frame.loc[frame.day.eq(4), ["target", "price"]] = "invalid"
        frame.to_csv(self.root / "train.csv.gz", index=False)
        self.assertEqual(set(load_train("baseline", None, self.paths).day), {2})
        with self.assertRaises(PermissionError):
            load_train(4, None, self.paths)

    def test_invalid_group(self):
        frame = self.train[self.train.day.isin([0, 2])].copy()
        frame.loc[frame.day == 2, "search_id"] = frame.search_id.iloc[0]
        with self.assertRaises(ValueError):
            make_split(frame, "select")
