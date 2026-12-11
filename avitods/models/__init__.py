"""Ranking adapters."""
from . import catboost, lightgbm, xgboost

ADAPTERS = {"lightgbm": lightgbm, "xgboost": xgboost, "catboost": catboost}
EXTENSIONS = {"lightgbm": ".txt", "xgboost": ".ubj", "catboost": ".cbm"}
CONFIGS = {
    "lgb": ("lightgbm", "cpu", lightgbm.PARAMS),
    "xgb": ("xgboost", "gpu", xgboost.PARAMS),
    "cat_gpu": ("catboost", "gpu", catboost.GPU),
    "cat_cpu": ("catboost", "cpu", catboost.CPU),
}


def configuration(kind, blocks="ABC", trees=300):
    library, device, params = CONFIGS[kind]
    return dict(kind=kind, library=library, device=device, blocks=blocks, trees=trees,
                params=params.copy(), predict_device="cpu")
