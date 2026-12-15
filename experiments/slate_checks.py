"""Diagnostic paired intervals, preserving all searches and official weighting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from avitods.config import DATA, EXPECTED, read_json, sha
from avitods.data import SPLITS
from rerank.run import STAGES, paired


def query_interval(diff, query):
    """Resample query clusters, retaining all their searches in each draw."""
    if not diff.index.equals(query.index) or diff.empty:
        raise ValueError("Different or empty samples")
    grouped = diff.groupby(query, sort=True).agg(["sum", "size"])
    sums, counts = grouped["sum"].to_numpy(), grouped["size"].to_numpy()
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20):
        sample = rng.integers(len(sums), size=(100, len(sums)))
        draws.append(sums[sample].sum(axis=1) / counts[sample].sum(axis=1))
    return {"clusters": len(grouped), "max_size": int(counts.max()),
            "ci95": np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist()}


def read_groups(path, searches):
    """Read only query context after prediction. Never read a label column."""
    cols = ["search_id", "day", "query", "user_history_present"]
    metadata = []
    with pd.read_csv(path, usecols=cols, dtype="string", keep_default_na=False,
                     chunksize=100_000) as chunks:
        for chunk in chunks:
            current = chunk[chunk.search_id.isin(searches)]
            metadata.append(current.drop_duplicates())
    frame = pd.concat(metadata, ignore_index=True).drop_duplicates()
    if frame.search_id.duplicated().any():
        raise ValueError("Expected constant query and history within evaluated groups")
    context = frame.set_index("search_id").loc[searches]
    context["query"] = context["query"].str.casefold().str.replace("ё", "е").str.strip()
    return context


def combine(paths, train_path):
    pieces = []
    identity = None
    for path in paths:
        manifest = read_json(path / "manifest.json")
        current = [manifest[k] for k in ("config_sha256", "inputs", "baseline_config_sha256",
                                         "component_sha256", "sources")]
        if identity is not None and identity != current:
            raise ValueError("Mismatched data or configurations")
        identity = current
        for stage in STAGES:
            summary = path / f"{stage}.json"
            if not summary.exists():
                continue
            day = SPLITS[stage][1]
            frame = pd.read_csv(path / f"{stage}-per-search.csv.gz",
                                index_col=0, dtype={0: "string"}).rename_axis("search_id")
            report = read_json(summary)
            if (report["validation_day"] != day or len(frame) != EXPECTED[day]
                    or frame.isna().any().any()
                    or any(abs(frame[name].mean() - metric["ndcg"]) > 1e-12
                           for name, metric in report["metrics"].items())):
                raise ValueError("Inconsistent stage report")
            pieces.append(frame.assign(day=day))
    if not pieces or identity[1]["train.csv.gz"] != sha(train_path):
        raise ValueError("Missing evaluation results or different input data")
    return pd.concat(pieces, verify_integrity=True)


def summary(frame, groups):
    if not np.array_equal(frame.day, groups.day.astype(int)):
        raise ValueError("Unexpected split")
    ref = frame["slate-02"] if "slate-02" in frame else frame["formula-leader-04"]
    diff = frame.ensemble - ref
    results = {
        "searches": len(frame), "ndcg": frame.drop(columns="day").mean().to_dict(),
        "vs_control": paired(frame.ensemble, ref),
        "by_query": query_interval(diff, groups["query"]),
    }
    for name, mask in [("with_history", groups.user_history_present == "1"),
                       ("cold", groups.user_history_present == "0"),
                       ("digits", groups["query"].str.contains(r"\d"))]:
        results[name] = {"n": int(mask.sum()), "delta": float(diff[mask].mean())}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    train_path = args.data_dir / "train.csv.gz"
    frame = combine(args.runs, train_path)
    groups = read_groups(train_path, frame.index)
    cohorts = {str(d): frame.day == d for d in sorted(frame.day.unique())}
    cohorts.update(later=frame.day > 2, all=frame.day >= 2)
    results = {key: summary(frame[mask], groups[mask])
               for key, mask in cohorts.items() if mask.any()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
