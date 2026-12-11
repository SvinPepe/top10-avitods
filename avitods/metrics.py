import numpy as np
import pandas as pd

from .config import KEYS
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
