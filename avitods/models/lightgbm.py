import lightgbm as lgb
import numpy as np

from ..features import UNKNOWN

PARAMS = dict(objective="lambdarank", device_type="cpu", label_gain=[0, 1, 2, 3],
              lambdarank_truncation_level=13, lambdarank_norm=True, learning_rate=0.05,
              num_leaves=15, max_depth=5, min_data_in_leaf=200, lambda_l2=5,
              max_bin=255, deterministic=True, force_col_wise=True, num_threads=4,
              seed=42, verbosity=-1)


def matrix(dataset):
    X = dataset.X.copy(deep=False)
    for col in dataset.categorical_features:
        X[col] = X[col].cat.remove_categories([UNKNOWN]).cat.codes.astype(np.int32)
    return X


def train_model(dataset, config):
    train = lgb.Dataset(matrix(dataset), label=dataset.y, group=dataset.group_sizes,
                        categorical_feature=dataset.categorical_features)
    return lgb.train(config["params"], train, num_boost_round=config["trees"])


def predict(model, dataset, iterations):
    return model.predict(matrix(dataset), num_iteration=iterations, num_threads=4)


def save_model(model, path):
    model.save_model(str(path))


def load_model(path):
    return lgb.Booster(model_file=str(path))
