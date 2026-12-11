from catboost import CatBoost, Pool
import numpy as np

from ..features import MISSING

COMMON = dict(depth=6, learning_rate=0.05, l2_leaf_reg=5, border_count=128,
              boosting_type="Plain", random_seed=42, thread_count=4,
              allow_writing_files=False, use_best_model=False, verbose=False)
GPU = dict(COMMON, loss_function="YetiRank", task_type="GPU", devices="0", gpu_ram_part=0.75)
CPU = dict(COMMON, task_type="CPU", loss_function=(
    "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"))


def matrix(dataset):
    X = dataset.X.copy(deep=False)
    for col in dataset.categorical_features:
        X[col] = X[col].astype(object).fillna(MISSING).astype(object)
    groups = np.repeat(np.arange(len(dataset.group_sizes)), dataset.group_sizes)
    return Pool(X, label=dataset.y, cat_features=dataset.categorical_features,
                group_id=groups, thread_count=4)


def train_model(dataset, config):
    params = dict(config["params"], iterations=config["trees"])
    model = CatBoost(params)
    model.fit(matrix(dataset))
    if model.get_all_params()["task_type"] != params["task_type"]:
        raise RuntimeError("CatBoost device mismatch")
    return model


def predict(model, dataset, iterations):
    return model.predict(matrix(dataset), ntree_end=iterations, task_type="CPU", thread_count=4)


def save_model(model, path):
    model.save_model(str(path))


def load_model(path):
    return CatBoost().load_model(str(path))
