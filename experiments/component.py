"""Shared implementation of the research CatBoost component."""
from dataclasses import replace

import pandas as pd

from avitods.features import dataset
from . import formulas, preconfirm


def needs_extra(columns):
    return any(field in formulas.EXTRA for name in columns for field in name.split("__"))


def extend(data, extra, columns):
    if not columns:
        return data
    additions = formulas.build(data.X, data.keys.search_id, extra, columns)
    x = pd.concat([data.X, additions], axis=1)
    return replace(data, X=x, feature_names=list(x))


def make_dataset(frame, schema, config, *, training=False):
    data = dataset(frame, schema, training=training)
    columns = config["features"]
    extra = None
    if needs_extra(columns):
        raw = frame.loc[data.X.index].drop(columns="target", errors="ignore")
        extra = preconfirm.extra_features(raw)
    return extend(data, extra, columns)


def fit(data, config):
    variant = "H4" if config["offset"] else preconfirm.CONTROL
    return preconfirm.train_model(data, dict(config, trees=config["trained_trees"]), variant)


def predict(model, data, config):
    variant = "H4" if config["offset"] else preconfirm.CONTROL
    return preconfirm.predict(model, data, config["trees"], variant)
