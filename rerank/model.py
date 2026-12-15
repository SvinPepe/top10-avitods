"""Additive ranking with a linear first stage and a QuerySoftMax correction."""
from dataclasses import dataclass

from catboost import CatBoost, Pool
import numpy as np
import pandas as pd

from avitods.config import KEYS
from avitods.data import RankingDataset
from experiments.preconfirm import initial_score
from . import context, linear


def normalized_gain(labels, sizes):
    """Compute target / IDCG@10 for training. Items past rank 10 can be relevant."""
    y = np.asarray(labels, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.int64)
    if (y.shape != (sizes.sum(),) or not np.isin(y, (0, 1, 3)).all()
            or not len(sizes) or (sizes <= 0).any()):
        raise ValueError("Invalid training labels or groups")
    groups = np.repeat(np.arange(len(sizes)), sizes)
    positions = np.arange(len(y)) - (sizes.cumsum() - sizes)[groups]
    ideal = np.lexsort((-y, groups))
    discounts = (positions < 10) / np.log2(positions + 2)
    idcg = np.bincount(groups, weights=y[ideal] * discounts)
    return y / np.where(idcg[groups] > 0, idcg[groups], 1.0)


def tree_features(data):
    groups = np.repeat(np.arange(len(data.group_sizes)), data.group_sizes)
    x = data.X.drop(columns=context.DROP)
    return pd.concat([x, context.relative_text(x, groups)], axis=1)


def linear_features(raw, data, x):
    if "target" in raw or not data.keys.equals(raw[KEYS]):
        raise ValueError("Expected unlabelled rows aligned to the ranking data")
    return linear.design(raw, x, data.group_sizes, initial_score(data))


@dataclass
class Ranker:
    trees: list[CatBoost]
    linear_model: linear.ConditionalLogit
    linear_weight: float
    sequential: bool

    @classmethod
    def fit(cls, raw, data: RankingDataset, spec):
        if data.y is None:
            raise ValueError("No training labels")
        x = tree_features(data)
        return cls.fit_design(data, spec, x, linear_features(raw, data, x))

    @classmethod
    def fit_design(cls, data, spec, x, linear_x):
        """Share the estimator across feature sets, keeping the same objective."""
        if (data.y is None or not data.keys.index.equals(x.index)
                or not x.index.equals(linear_x.index) or "target" in x or "target" in linear_x):
            raise ValueError("Invalid training design")
        gain = normalized_gain(data.y, data.group_sizes)
        offset = initial_score(data)
        logit = linear.ConditionalLogit.fit(linear_x, data.group_sizes, gain, offset,
                                            spec["penalty"])
        # In sequential mode this is the initial approximation of the SAME
        # objective on the training set. No labels or fitted margins are
        # appended to the tree features.
        sequential = spec["mode"] == "sequential"
        if sequential:
            offset = offset + spec["linear_weight"] * logit.predict(linear_x)
        del linear_x
        groups = np.repeat(np.arange(len(data.group_sizes)), data.group_sizes)
        pool = Pool(x, label=gain, group_id=groups, baseline=offset, thread_count=4)
        trees = []
        for seed in spec["seeds"]:
            params = dict(spec["params"], random_seed=seed)
            trees.append(CatBoost(params).fit(pool))
        return cls(trees, logit, spec["linear_weight"], sequential)

    def predict(self, raw, data: RankingDataset):
        if data.y is not None:
            raise ValueError("Prediction data must be unlabelled")
        x = tree_features(data)
        return self.predict_design(data, x, linear_features(raw, data, x))

    def predict_design(self, data, x, design):
        if (data.y is not None or not data.keys.index.equals(x.index)
                or not x.index.equals(design.index) or "target" in x or "target" in design):
            raise ValueError("Invalid inference design")
        offset = initial_score(data)
        pool = Pool(x, thread_count=4)
        corrections = [model.predict(pool, thread_count=4) for model in self.trees]
        tree = np.mean(corrections, axis=0)
        linear_score = self.linear_model.predict(design)
        start = offset + self.linear_weight * linear_score
        result = {"conditional_logit": offset + linear_score}
        if self.sequential:
            result["initial_margin"] = start
            result["ensemble"] = start + tree
        else:
            result["query_softmax"] = offset + tree
            result["ensemble"] = start + (1 - self.linear_weight) * tree
        return result
