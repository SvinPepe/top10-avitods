"""Replay selection on disjoint subsets of the already explored day 2."""
from collections import Counter

import numpy as np

from avitods.config import SEED, sha
from . import history, runner


def replay(scores, names, reference, repeats=200):
    scores = np.asarray(scores, dtype=float)
    if scores.shape[0] < 2 or not np.isfinite(scores).all():
        raise ValueError("Expected at least two searches with finite scores")
    rng = np.random.default_rng(SEED)
    wins = Counter()
    selected, evaluated = [], []
    for _ in range(repeats):
        order = rng.permutation(len(scores))
        a, b = np.split(scores[order], [len(order) // 2])
        first, second = a.mean(axis=0), b.mean(axis=0)
        winner = int(first.argmax())
        wins[names[winner]] += 1
        selected.append(first[winner] - first[reference])
        evaluated.append(second[winner] - second[reference])
    return dict(repeats=repeats, seed=SEED, selected_counts=dict(wins),
                mean_selection_delta=float(np.mean(selected)),
                mean_other_half_delta=float(np.mean(evaluated)),
                other_half_positive_fraction=float(np.mean(np.asarray(evaluated) > 0)))


def audit(db, paths):
    report, base = history.evidence(paths)
    checksum = sha(paths.file("comparison", history.STUDY))
    recall = report["results"][history.CONTROL]["contact_recall"]
    # One completed measurement per configuration, matching parent_scores.
    names, columns = [history.CONTROL], [base[history.CONTROL]]
    for row in db.execute("""
        SELECT idea, json_extract(metrics, '$.contact_recall') AS recall
        FROM runs WHERE status='completed' AND rowid IN (
            SELECT max(rowid) FROM runs WHERE status='completed' GROUP BY idea
        ) ORDER BY idea
    """):
        name = row["idea"]
        if name == history.CONTROL or row["recall"] is None or row["recall"] < recall:
            continue
        _, values = runner.parent_scores(db, paths, name, base, checksum)
        names.append(name)
        columns.append(values)
    scores = np.column_stack(columns)
    leader = int(scores.mean(axis=0).argmax())
    return dict(day=2, searches=len(base), control_sha256=checksum, eligible=names,
                leader=names[leader], leader_ndcg=float(scores[:, leader].mean()),
                **replay(scores, names, 0))
