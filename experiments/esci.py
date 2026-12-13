"""Day-2 multi-seed averaging and ESCI P(1) + 3P(3) comparisons over a CatBoost parent."""
import numpy as np
from catboost import CatBoost, Pool

from avitods.config import KEYS
from avitods.features import MISSING
from avitods.models.ensemble import blend_predictions
from avitods.pipeline import score_hash
from . import component

SEED_43 = "seed_43"
SEED_44 = "seed_44"
SEED_BLEND = "seed_blend"
ESCI_SOLO = "esci_expected"
ESCI_BLEND = "cat_esci_rank"
EXTRA_SEEDS = {SEED_43: 43, SEED_44: 44}
MODES = (SEED_43, SEED_44, SEED_BLEND, ESCI_SOLO, ESCI_BLEND)
SEEDS = (42, 43, 44)
WEIGHTS = (3, 1)


def contact_share(y):
    """Empirical share of contact actions among all positive labels on training rows."""
    labels = np.asarray(y)
    if not np.isin(labels, (0, 1, 3)).all():
        raise ValueError("Expected target labels in {0, 1, 3}")
    positives = int((labels > 0).sum())
    if positives == 0:
        raise ValueError("Expected at least one positive training action")
    contacts = int((labels == 3).sum())
    return float(np.clip(contacts / positives, 1e-6, 1.0 - 1e-6))


def multiclass_baseline(data, q):
    """Build 3-class log-odds margins so P(1)+P(3)=pctr and P(3)/(P(1)+P(3))=q at iteration 0."""
    raw = data.X["pctr"].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("pctr outside probability range")
    if not 0.0 < q < 1.0:
        raise ValueError("Expected contact share in (0, 1)")
    p = np.clip(raw, 1e-4, 1.0 - 1e-4)
    odds = p / (1.0 - p)
    zeros = np.zeros(len(p), dtype=np.float64)
    return np.column_stack([zeros, np.log((1.0 - q) * odds), np.log(q * odds)]).astype(np.float32)


def multiclass_pool(data, q=None, *, labelled=False):
    """Construct a pointwise CatBoost Pool with optional 3-class pctr baseline."""
    X = data.X.copy(deep=False)
    for col in data.categorical_features:
        X[col] = X[col].astype(object).fillna(MISSING).astype(object)
    y = None
    if labelled:
        raw_y = np.asarray(data.y)
        y = np.where(raw_y == 0, 0, np.where(raw_y == 1, 1, 2))
    pool = Pool(X, label=y, cat_features=data.categorical_features, thread_count=4)
    if labelled:
        pool.set_baseline(multiclass_baseline(data, q))
    return pool


def fit_multiclass(data, config):
    """Fit CPU MultiClass CatBoost over all day-0 impressions using the 3-class pctr baseline."""
    q = contact_share(data.y)
    pool = multiclass_pool(data, q, labelled=True)
    params = dict(config["params"], iterations=config["trained_trees"],
                  loss_function="MultiClass", classes_count=3, task_type="CPU")
    model = CatBoost(params)
    model.fit(pool)
    if model.get_all_params()["task_type"] != "CPU":
        raise RuntimeError("Unexpected device")
    return model, q


def predict_expected(model, data, trees, q):
    """Predict calibrated P(1) + 3*P(3) by adding the 3-class pctr baseline exactly once."""
    pool = multiclass_pool(data, labelled=False)
    raw = np.asarray(
        model.predict(pool, prediction_type="RawFormulaVal",
                      ntree_end=trees, task_type="CPU", thread_count=4),
        dtype=np.float64,
    )
    if raw.shape != (len(data.X), 3):
        raise ValueError(f"Expected 3-class margins, got {raw.shape}")
    margins = raw + multiclass_baseline(data, q)
    shifted = margins - margins.max(axis=1, keepdims=True)
    exp_margins = np.exp(shifted)
    probs = exp_margins / exp_margins.sum(axis=1, keepdims=True)
    return (probs[:, 1] + 3.0 * probs[:, 2]).astype(np.float64)


def fit_seed(data, config, seed):
    """Fit the parent YetiRank configuration with an explicit random_seed override."""
    seeded = dict(config, params=dict(config["params"], random_seed=seed))
    return component.fit(data, seeded)


def rank_blend(keys, score_arrays, weights):
    """Combine multiple score arrays via exact integer rank averaging."""
    frames = [keys.assign(score=s) for s in score_arrays]
    result = blend_predictions(frames, list(weights))
    if not result[KEYS].equals(keys.reset_index(drop=True)):
        raise ValueError("Blending changed candidate order")
    return result.score.to_numpy()


def _verified_entry(entry, original, label):
    if entry is None or entry["parent"] != original:
        raise ValueError(f"Missing or mismatched {label} cache for this parent")
    if not np.isfinite(entry["scores"]).all() or score_hash(entry["scores"]) != entry["hash"]:
        raise ValueError(f"Changed cached {label} scores")
    return entry


def validate_cache(mode, parts, original):
    """Ensure prerequisite cached predictions exist before fitting a blend comparison."""
    if mode == SEED_BLEND:
        cache = parts.get("seed_cache") or {}
        for seed in (43, 44):
            _verified_entry(cache.get(seed), original, f"seed {seed}")
    elif mode == ESCI_BLEND:
        _verified_entry(parts.get("esci_cache"), original, "ESCI")


def evaluate_seed_blend(test, cat_scores, expected_hash, seed_cache, original):
    """Return 3-seed score average plus 2-seed score and 3-seed rank diagnostics."""
    if score_hash(cat_scores) != expected_hash:
        raise ValueError("CatBoost parent predictions changed")
    c43 = _verified_entry((seed_cache or {}).get(43), original, "seed 43")
    c44 = _verified_entry((seed_cache or {}).get(44), original, "seed 44")
    s42 = cat_scores.astype(np.float64)
    s43 = c43["scores"].astype(np.float64)
    s44 = c44["scores"].astype(np.float64)
    three_score = (s42 + s43 + s44) / 3.0
    two_score = (s42 + s43) / 2.0
    three_rank = rank_blend(test.keys, (cat_scores, c43["scores"], c44["scores"]), (1, 1, 1))
    return three_score, two_score, three_rank


def evaluate_esci_blend(test, cat_scores, expected_hash, esci_cache, original):
    """Return 3:1 and 1:1 exact rank blends of parent CatBoost and ESCI P(1)+3P(3)."""
    if score_hash(cat_scores) != expected_hash:
        raise ValueError("CatBoost parent predictions changed")
    cached = _verified_entry(esci_cache, original, "ESCI")
    return (rank_blend(test.keys, (cat_scores, cached["scores"]), WEIGHTS),
            rank_blend(test.keys, (cat_scores, cached["scores"]), (1, 1)))
