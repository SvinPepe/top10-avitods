"""Day-2 comparison on a measured CatBoost parent's feature matrices."""
import lightgbm as lgb
import numpy as np

from avitods.config import KEYS
from avitods.models import lightgbm
from avitods.models.ensemble import blend_predictions
from avitods.pipeline import score_hash
from .preconfirm import initial_score

SOLO = "lgb_offset"
BLEND = "cat_lgb_rank"
TREES = 50
WEIGHTS = (3, 1)


def fit(data):
    train = lgb.Dataset(
        lightgbm.matrix(data), label=data.y, group=data.group_sizes,
        categorical_feature=data.categorical_features, init_score=initial_score(data),
    )
    return lgb.train(lightgbm.PARAMS.copy(), train, num_boost_round=TREES)


def predict(model, data):
    # Dataset.init_score is not part of the saved booster.
    return lightgbm.predict(model, data, TREES) + initial_score(data)


def blend(keys, cat_scores, light_scores, weights=WEIGHTS):
    frames = [keys.assign(score=s) for s in (cat_scores, light_scores)]
    result = blend_predictions(frames, weights)
    if not result[KEYS].equals(keys.reset_index(drop=True)):
        raise ValueError("Blending changed candidate order")
    return result.score.to_numpy()


def evaluate_blend(test, cat_scores, expected_hash, cached, config):
    if score_hash(cat_scores) != expected_hash:
        raise ValueError("CatBoost parent predictions changed")
    if cached is None or cached["parent"] != config:
        raise ValueError("Run the matching LightGBM idea first in the same cycle")
    light = cached["scores"]
    if not np.isfinite(light).all() or score_hash(light) != cached["hash"]:
        raise ValueError("Changed LightGBM scores")
    return (blend(test.keys, cat_scores, light),
            blend(test.keys, cat_scores, light, (1, 1)))
