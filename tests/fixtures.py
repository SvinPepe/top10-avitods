from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from avitods.config import KEYS, Paths
from avitods.data import NUMBERS


def fixture(days, groups=4, size=12):
    rng = np.random.default_rng(42)
    rows = []
    for day in days:
        for group in range(groups):
            for i in range(1 if group == 0 else size):
                rows.append(dict(
                    search_id=f"{day:02}-{group}", item_id=str(i), day=day,
                    category=str(group % 3), location_id=None if i == 2 else str(i % 4),
                    query="Ёж 42", title=None if i == 0 else "еж 42 [скрыто]",
                    target=0 if group == 1 else [3, 0, 1, 0][i % 4],
                    **{col: float(rng.random()) for col in NUMBERS},
                ))
    frame = pd.DataFrame(rows)
    frame["user_history_present"] = frame.category.astype(float).replace(2, np.nan)
    frame["pctr"] = frame.target / 5 + rng.random(len(frame)) * 0.25
    return frame


class TemporaryData(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = Paths(self.root, self.root / "out")
        packer = Path(__file__).with_name("synthetic_packer.py")
        for module in ("config", "pipeline", "submission"):
            self.enterContext(patch(f"avitods.{module}.PACKER", packer))
        self.train = fixture(range(5))
        self.test = fixture(range(8, 13)).drop(columns="target")
        self.train.to_csv(self.root / "train.csv.gz", index=False)
        self.test.to_csv(self.root / "test.csv.gz", index=False)
        self.template = self.test[KEYS].iloc[::-1].reset_index(drop=True).assign(score=0)
        self.template.to_csv(self.root / "sample_submission.csv", index=False)
