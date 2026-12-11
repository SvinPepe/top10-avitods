"""Exact rank blending and paired one-standard-error selection."""
import numpy as np
import pandas as pd

from ..config import KEYS, WEIGHTS
from ..data import validate_keys


def aligned(predictions):
    rows = []
    for frame in predictions:
        validate_keys(frame)
        scores = frame.set_index(KEYS).score.sort_index()
        if not np.isfinite(scores).all() or (rows and not scores.index.equals(rows[0].index)):
            raise ValueError("Incompatible predictions")
        rows.append(scores)
    return rows


def blend_predictions(predictions, weights):
    if not predictions or len(predictions) != len(weights):
        raise ValueError("Missing components")
    total = None
    for scores, k in zip(aligned(predictions), weights, strict=True):
        if type(k) is not int or k <= 0:
            raise ValueError("Expected positive integer coefficients")
        ranks = scores.groupby(level=0).rank(method="average", ascending=False)
        term = (2 * ranks).astype("int64") * k
        total = -term if total is None else total - term
    return total.rename("score").reset_index()


def complexity(spec):
    models = spec["components"]
    return (len(models), sum(len(m["blocks"]) for m in models), sum(m["trees"] for m in models),
            sum(m["device"] == "gpu" for m in models), spec["id"],
            tuple((m["id"], m["trees"]) for m in models))


def leader(rows):
    if not rows:
        raise ValueError("No trainable candidates")
    return min(rows, key=lambda row: (-row["values"].mean(), complexity(row["spec"])))


def choose(rows):
    best = leader(rows)["values"]
    if len(best) < 2:
        raise ValueError("At least two searches required")
    eligible = []
    for row in rows:
        values = row["values"]
        if not values.index.equals(best.index) or not np.isfinite(values).all():
            raise ValueError("Inconsistent per-search scores")
        diff = best - values
        if diff.mean() <= diff.std(ddof=1) / np.sqrt(len(diff)):
            eligible.append(row)
    return min(eligible, key=lambda row: complexity(row["spec"]))


def ensembles(rows):
    libraries = ("lightgbm", "xgboost", "catboost")
    representatives = {}
    for lib in libraries:
        candidates = [row for row in rows if row["spec"]["components"][0]["library"] == lib]
        if candidates:
            representatives[lib] = choose(candidates)
    for name, weights in WEIGHTS.items():
        needed = [(lib, k) for lib, k in zip(libraries, weights) if k]
        if all(lib in representatives for lib, _ in needed):
            parts = [representatives[lib] for lib, _ in needed]
            spec = {"id": name, "components": [r["spec"]["components"][0] for r in parts],
                    "weights": [k for _, k in needed]}
            yield spec, parts


def similarity(left, right, base):
    a, b = aligned([left["prediction"], right["prediction"]])
    ranks = [s.groupby(level=0).rank(ascending=False) for s in (a, b)]
    tops = [s.groupby(level=0).rank(method="first", ascending=False).le(10) for s in (a, b)]
    overlap = (tops[0] & tops[1]).groupby(level=0).sum() / tops[0].groupby(level=0).sum()
    corr = ranks[0].corr(ranks[1])
    x, y = left["values"] - base, right["values"] - base
    return {"rank_correlation": float(corr) if np.isfinite(corr) else None,
            "top10_overlap": float(overlap.mean()),
            "a_improves_below_baseline_b": float(((x > 0) & (y < 0)).mean()),
            "b_improves_below_baseline_a": float(((y > 0) & (x < 0)).mean())}
