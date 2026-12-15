"""Post-fit checks for queries and category histories. Reads no target column."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from avitods.config import DATA
from experiments.slate_checks import combine
from rerank.run import paired


def groups(path):
    cols = ["search_id", "query", "day", "user_logcat_hours_since_view"]
    parts = []
    for frame in pd.read_csv(path, usecols=cols, keep_default_na=False,
                             dtype={"search_id": "string", "query": "string"}, chunksize=100_000):
        frame["hours"] = pd.to_numeric(frame.user_logcat_hours_since_view.replace("", np.nan))
        parts.append(frame.groupby("search_id", sort=False).agg(
            day=("day", "first"), query=("query", "first"), hours=("hours", "min")))
    result = pd.concat(parts).groupby(level=0, sort=False).agg(
        {"day": "first", "query": "first", "hours": "min"})
    result["query"] = result["query"].str.casefold().str.replace("ё", "е").str.strip()
    return result


def masks(frame, first_day):
    key = frame["query"]
    return {"unseen": key.map(first_day).fillna(100) > frame.day - 2,
            "seen": key.map(first_day).fillna(100) <= frame.day - 2,
            "recent": frame.hours < 24, "older": frame.hours >= 48,
            "missing_category": frame.hours.isna()}


def run(paths):
    train = groups(DATA / "train.csv.gz")
    first = train.groupby("query").day.min()
    scores = combine(paths, DATA / "train.csv.gz")
    scores = scores[scores.day > 2]
    report = {}
    for name, frame in [("valid_all", train[train.day >= 3]),
                        ("test", groups(DATA / "test.csv.gz"))]:
        report[name] = {"n": len(frame), **{
            k: float(v.mean()) for k, v in masks(frame, first).items()}}
    for name, mask in masks(train.loc[scores.index], first).items():
        data = scores[mask]
        control = "slate-02" if "slate-02" in data else "formula-leader-04"
        report[name] = {"n": len(data), **paired(data.ensemble, data[control])}
    return report


if __name__ == "__main__":
    import sys
    print(json.dumps(run(list(map(Path, sys.argv[1:]))), indent=2))
