"""Conditional logit with an offset and L2-regularized utility coefficients."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .context import nearest_age_gap, neighbors, standardize


def design(raw, x, sizes, offset):
    """Build a label-free design matrix. x includes relative_text()."""
    if "target" in raw or "target" in x or not raw.index.equals(x.index):
        raise ValueError("Unexpected labels or misaligned features")
    groups = np.repeat(np.arange(len(sizes)), sizes)
    near = neighbors(raw, sizes)

    def z(v):
        return standardize(v, groups)

    def freq(v):
        return v.groupby([groups, v], sort=False, dropna=False).transform("size")

    p, pz = x.pctr, x.pctr_z.clip(-2, 3)
    mean = p.groupby(groups, sort=False).transform("mean")
    high = (mean > 0.16).astype(np.float32)
    log_age, age_rank = x.log_age, x.age_rank
    price = x.price_delta.clip(-2.5, 2.5)
    scaled = x.robust_price.clip(-2, 2)
    abs_price = x.price_delta.abs().clip(upper=2)
    seen, cat, visits = x.seen_item, x.log_user_logcat_views_7d, x.log_user_views_7d
    dist = x.distance_rank
    delta = x.price_vs_user_logcat_median_7d
    abs_delta = x.absolute_price_delta.clip(upper=2)
    recent = np.exp(-x.user_logcat_hours_since_view / 36)
    length = x.query_length.clip(upper=5)
    title = raw.title.fillna("")
    chars = title.str.len()
    seconds = nearest_age_gap(raw.item_age_days, groups)
    trailing = np.zeros(len(raw), np.float32)
    for j in range(1, 7):
        trailing[raw.price.mod(10 ** j).eq(0)] = j
    scale = np.floor(np.log10(raw.price.where(raw.price.gt(0))))
    local = z(near.gram_cos)
    q, t = local.clip(-2, 3), x.sim_z.clip(-2, 3)
    columns = {
        # Calibration of the external probability and its within-search position.
        "rank": x.pctr_rank, "p": p, "gap": x.pctr_gap, "logit": offset,
        "p_z": x.pctr_z, "top": x.pctr_rank < 0.04, "last": x.pctr_rank > 0.9,
        "logit_high": offset * high, "rank_high": high * x.pctr_rank,
        "z_high": x.pctr_z * high, "z_squared": x.pctr_z ** 2,
        "floored": np.maximum(offset, -4),
        # Buyer history and the position of this price within the slate.
        "seen": seen, "repeat": x.log_user_item_views_7d,
        "time": np.log1p(x.user_item_hours_since_view), "seen_active": seen * visits,
        "cat": cat, "cat_share": x.user_logcat_view_share_7d, "recent": recent,
        "history": x.price_history, "price_user": delta.clip(-3, 3),
        "abs_user": x.absolute_price_delta.clip(upper=2.5), "dist": dist,
        "dist_gap": x.distance_gap.clip(upper=2),
        "proximity": np.exp(-3 * x.absolute_price_delta.clip(upper=2.5)),
        "dist_recent": recent * dist, "dist_cat": cat * dist, "dist_active": dist * visits,
        "exact_price": x.absolute_price_delta == 0, "p_seen": x.pctr_z * seen,
        "log_age": log_age, "age_rank": age_rank, "new": np.exp(-raw.item_age_days / 3),
        "age_recent": age_rank * recent, "price": price, "price_rank": x.price_rank,
        "robust": scaled, "free": x.zero_price, "abs_price": abs(price),
        "abs_robust": abs(scaled), "cheap": np.maximum(-scaled, 0),
        "center": abs(x.price_rank - 0.5), "typical": np.exp(-abs(price)),
        "price_high": price * high, "age_high": age_rank * high,
        # Text, title style, and near-simultaneous listings.
        "query_cover": x.query_coverage, "title_cover": x.title_coverage,
        "trig": x.trigram_cover, "dice": x.trigram_dice, "length": x.title_length,
        "exact": x.query_in_title, "numbers": x.number_cover, "conflict": x.conflict,
        "overlap": x.overlap, "jaccard": x.jaccard, "cover_z": x.tc_z,
        "dice_z": x.td_z, "dice_rank": x.td_rank, "cover_rank": x.t_rank,
        "sim_z": x.sim_z, "sim_rank": x.sim_rank, "query_trig": x.tc_z * length,
        "query_dice": x.td_z * length, "full": x.trigram_cover == 1,
        "batch": np.exp(-seconds / 120), "hour": np.exp(-seconds / 1800),
        "trailing": trailing, "precision": (scale - trailing).clip(upper=5),
        "chars": chars, "chars_z": z(chars), "extra": near.extra_words,
        "first": near.first_match.clip(upper=3),
        "punctuation": title.str.count(r"[^\w\s]"), "latin": title.str.count("[a-zA-Z]"),
        "title_freq": np.log(freq(title.str.lower())), "price_freq": np.log(freq(raw.price)),
        # Compare to similar titles in the current search.
        "gram_pctr": near.gram_pctr, "gram_other": near.gram_other_pctr,
        "word_pctr": near.word_pctr, "word_other": near.word_other_pctr,
        "gram_cos": near.gram_cos, "word_cos": near.word_cos,
        "gram_z": z(near.gram_pctr), "word_z": z(near.word_pctr), "local": local,
        "avg": near.gram_avg, "best": near.gram_best,
        "similar_price": near.similar_price.clip(-2, 2),
        # Interactions allow the linear model to adjust its correction by context.
        "qp": q * pz, "tp": t * pz, "q2": q ** 2, "p_price": pz * abs_price,
        "p_user": pz * abs_delta, "p_age": pz * age_rank, "t_user": t * abs_delta,
        "tilt": delta.clip(-2.5, 2.5) * cat, "age_dist": dist * age_rank,
        "p_dist": pz * dist, "p_active": pz * visits, "q_age": q * age_rank,
        "p_pop": pz * near.gram_pctr, "t_high": t * high,
        "pop_high": near.gram_pctr * high, "price_rank_high": x.price_rank * high,
        "abs_price_high": high * abs_price, "seen_high": seen * high,
        "extra_z": z(near.extra_words), "title_z": z(x.title_coverage),
        "query_z": z(x.query_coverage), "price_z": z(x.price_delta.abs()),
        "abs_user_z": z(abs_delta), "price_sq": x.price_rank ** 2,
        "ratio": p / (mean + 0.01), "share_dist": x.user_logcat_view_share_7d * dist,
        "cos_rank": near.gram_cos.groupby(groups, sort=False).rank(pct=True),
        "pop_sq": near.gram_pctr ** 2, "expensive": x.price_rank > 0.9,
        "other_z": z(near.gram_other_pctr), "low": x.price_rank < 0.1,
        "seen_price": abs_delta * seen,
    }
    return pd.DataFrame(columns, index=x.index, dtype=np.float32).fillna(0.0)


@dataclass
class ConditionalLogit:
    mean: pd.Series
    scale: pd.Series
    weights: np.ndarray

    def transform(self, x, dtype=np.float32):
        if not self.mean.index.equals(x.columns):
            raise ValueError("Changed linear feature order")
        # Scale in chunks to bound peak memory for the full training split.
        matrix = np.empty(x.shape, dtype)
        for start in range(0, len(x), 50_000):
            sl = slice(start, start + 50_000)
            block = ((x.iloc[sl] - self.mean) / self.scale).to_numpy()
            matrix[sl] = np.clip(block, -5, 5)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite linear features")
        return matrix

    def predict(self, x):
        return self.transform(x) @ self.weights

    @classmethod
    def fit(cls, x, sizes, gain, offset, penalty):
        """Minimize group cross-entropy with linear NDCG gains as weights."""
        model = cls(x.mean(), x.std().clip(lower=0.05), np.zeros(x.shape[1]))
        # L-BFGS needs reliable changes in the loss even on tiny slates.
        features = model.transform(x, dtype=np.float64)
        starts = sizes.cumsum() - sizes
        groups = np.repeat(np.arange(len(sizes)), sizes)
        mass = np.add.reduceat(gain, starts)
        total = gain.sum()
        if total <= 0 or penalty <= 0:
            raise ValueError("Expected positive gain and regularization")

        def objective(theta):
            # Subtract a per-query constant for numerical stability.
            margin = features @ theta + offset
            margin -= np.maximum.reduceat(margin, starts)[groups]
            exp = np.exp(margin)
            denom = np.add.reduceat(exp, starts)
            loss = (mass @ np.log(denom) - gain @ margin) / total
            residual = ((mass / denom)[groups] * exp - gain) / total
            gradient = features.T @ residual
            return (loss + 0.5 * penalty * (theta @ theta), gradient + penalty * theta)

        result = minimize(objective, model.weights, jac=True, method="L-BFGS-B",
                          options={"maxiter": 160, "ftol": 1e-10, "gtol": 1e-5})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"Linear fit failed: {result.message}")
        model.weights = result.x.astype(np.float32)
        return model
