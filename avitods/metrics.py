import numpy as np
import pandas as pd

from .config import KEYS, SEED
from .data import validate_keys


def ranked(keys, scores):
    validate_keys(keys)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(keys),) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    return keys[KEYS].assign(score=scores).sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True])


def evaluate(keys, target, scores):
    """Return macro NDCG and the aligned per-search series for paired comparisons."""
    y = np.asarray(target, dtype=np.float64)
    if y.shape != (len(keys),) or not np.isin(y, [0, 1, 3]).all():
        raise ValueError("Invalid relevance")
    keys = keys.reset_index(drop=True)

    def dcg(order):
        pos = order.groupby("search_id", sort=False).cumcount().to_numpy()
        top = pos < 10
        gains = y[order.index.to_numpy()[top]] / np.log2(pos[top] + 2.0)
        return pd.Series(gains).groupby(order.search_id.to_numpy()[top]).sum()

    ideal = dcg(ranked(keys, y))
    ideal = ideal[ideal > 0]
    if ideal.empty:
        raise ValueError("No searches with positive relevance")
    values = dcg(ranked(keys, scores)).loc[ideal.index] / ideal
    return float(values.mean()), values


def slices(frame, searches):
    groups = frame.groupby("search_id")
    size = groups.size().loc[searches]
    if groups.user_history_present.nunique(dropna=True).gt(1).any():
        raise ValueError("Inconsistent history flag within a search")
    # Treat partially missing history within a search as unknown rather than failing evaluation.
    mixed = groups.user_history_present.nunique(dropna=False).gt(1).loc[searches]
    history = groups.user_history_present.first().loc[searches].mask(mixed)
    return {"contact": groups.target.max().loc[searches].eq(3),
            "1-10": size.le(10), "11-35": size.between(11, 35),
            "36-50": size.between(36, 50), "51+": size.gt(50),
            "history_0": history.eq(0), "history_1": history.eq(1),
            "history_unknown": history.isna()}


def breakdown(values, base, masks):
    diff = values - base
    return {name: {"n": int(mask.sum()),
                   "ndcg": float(values[mask].mean()) if mask.any() else None,
                   "delta": float(diff[mask].mean()) if mask.any() else None,
                   "contribution": float(diff[mask].sum() / len(diff))}
            for name, mask in masks.items()}


def diagnostics(frame, scores, values, base, masks):
    if not values.index.equals(base.index):
        raise ValueError("Different evaluation cohorts")
    diff = (values - base).to_numpy()
    rng = np.random.default_rng(SEED)
    means = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(20)])
    order = ranked(frame[KEYS], scores)
    top = order.groupby("search_id").head(10)
    contacts = frame.target.eq(3)
    return {"ndcg": float(values.mean()), "E0": float(base.mean()), "searches": len(diff),
            "delta": float(diff.mean()), "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "contact_recall": float(contacts.loc[top.index].sum() / contacts.sum())
            if contacts.any() else None, "slices": breakdown(values, base, masks)}
