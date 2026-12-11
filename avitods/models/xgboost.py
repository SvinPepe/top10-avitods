import json

import xgboost as xgb

from ..features import UNKNOWN

PARAMS = dict(objective="rank:ndcg", device="cuda:0", tree_method="hist",
              ndcg_exp_gain=False, lambdarank_pair_method="topk",
              lambdarank_num_pair_per_sample=10, eta=0.05, max_depth=5,
              min_child_weight=5, reg_lambda=5, max_bin=256,
              subsample=1.0, colsample_bytree=1.0, nthread=4, seed=42)


def matrix(dataset, quantile=False):
    X = dataset.X.copy(deep=False)
    for col in dataset.categorical_features:
        X[col] = X[col].cat.remove_categories([UNKNOWN])
    constructor = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    data = constructor(X, label=dataset.y, enable_categorical=True, nthread=4)
    data.set_group(dataset.group_sizes)
    return data


def device(model):
    return json.loads(model.save_config())["learner"]["generic_param"]["device"]


def train_model(dataset, config):
    data = matrix(dataset, config.get("quantile", False))
    model = xgb.train(config["params"], data, num_boost_round=config["trees"])
    if device(model) != config["params"]["device"]:
        raise RuntimeError(f"XGBoost device mismatch: {device(model)}")
    return model


def predict(model, dataset, iterations):
    cpu = model.copy()
    cpu.set_param({"device": "cpu", "nthread": 4})
    if device(cpu) != "cpu":
        raise RuntimeError("XGBoost prediction requires CPU")
    return cpu.predict(matrix(dataset), iteration_range=(0, iterations))


def save_model(model, path):
    model.save_model(path)


def load_model(path):
    model = xgb.Booster()
    model.load_model(path)
    return model
