import re
import unicodedata

import numpy as np
import pandas as pd

from .config import KEYS
from .data import make_ranking_dataset

CATEGORICAL = ["category", "location_id"]
MISSING, UNKNOWN = "__MISSING__", "__UNKNOWN__"
SCHEMA_VERSION = 1
A = ["pctr", "log_price", "log_age", "category", "location_id", "zero_price",
     "size", "pctr_rank", "pctr_gap", "pctr_delta", "pctr_z", "price_rank",
     "price_delta", "age_rank", "location_share"]
B = ["query_length", "title_length", "overlap", "query_coverage", "title_coverage",
     "jaccard", "query_in_title", "numeric_match", "query_missing", "title_missing",
     "query_hidden", "title_hidden"]
VIEWS = ["user_views_7d", "user_item_views_7d", "user_logcat_views_7d"]
C = ["user_known", "user_history_present", "user_logcat_view_share_7d",
     "user_item_hours_since_view", "user_logcat_hours_since_view",
     "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]
HISTORY = C + ["log_" + col for col in VIEWS] + [
    "absolute_price_delta", "seen_item", "seen_category", "price_history"]


def fit_feature_schema(train, config):
    blocks = config["blocks"]
    if "target" in train or blocks not in ("A", "AB", "ABC"):
        raise ValueError("Invalid feature input")
    return {"version": SCHEMA_VERSION, "blocks": blocks,
            "names": A + (B if "B" in blocks else []) + (HISTORY if "C" in blocks else []),
            "categories": {k: sorted(train[k].dropna().astype(str).unique().tolist())
                           for k in CATEGORICAL}}


def _tokens(value):
    text = "" if pd.isna(value) else unicodedata.normalize("NFKC", value).casefold()
    return re.findall(r"[^\W_]+", text.replace("ё", "е").replace("[скрыто]", " ")), \
        not text, "[скрыто]" in text


def _text(query, title):
    q, qm, qh = _tokens(query)
    t, tm, th = _tokens(title)
    left, right = set(q), set(t)
    common = left & right
    n = len(common)
    return (len(q), len(t), n, n / max(1, len(left)), n / max(1, len(right)),
            n / max(1, len(left | right)), bool(q) and left <= right,
            any(s.isnumeric() for s in common), qm, tm, qh, th)


def build_features(frame, schema):
    if "target" in frame or schema["version"] != SCHEMA_VERSION:
        raise ValueError("Target or invalid schema")
    group = frame.search_id
    p = frame.pctr.groupby(group)
    size = p.transform("size")
    price = np.log1p(frame.price)
    delta = frame.pctr - p.transform("mean")
    std = p.transform("std", ddof=0)
    numeric = {
        "pctr": frame.pctr, "log_price": price, "log_age": np.log1p(frame.item_age_days),
        "zero_price": frame.price.eq(0), "size": size,
        "pctr_rank": p.rank(pct=True, ascending=False), "pctr_gap": p.transform("max") - frame.pctr,
        "pctr_delta": delta, "pctr_z": delta / std.mask(std == 0, 1),
        "price_rank": frame.price.groupby(group).rank(pct=True),
        "price_delta": price - price.groupby(group).transform("median"),
        "age_rank": frame.item_age_days.groupby(group).rank(pct=True),
        "location_share": group.groupby([group, frame.location_id],
                                        dropna=False).transform("size") / size,
    }
    if "B" in schema["blocks"]:
        text = np.fromiter((_text(q, t) for q, t in zip(frame["query"], frame.title)),
                           dtype=(np.float32, len(B)), count=len(frame))
        numeric.update(zip(B, text.T))
    if "C" in schema["blocks"]:
        numeric.update({k: frame[k] for k in C})
        numeric.update({"log_" + k: np.log1p(frame[k]) for k in VIEWS})
        numeric.update(absolute_price_delta=frame.price_vs_user_logcat_median_7d.abs(),
                       seen_item=frame.user_item_views_7d.gt(0),
                       seen_category=frame.user_logcat_views_7d.gt(0),
                       price_history=frame.user_logcat_median_view_price_7d.notna())
    X = pd.DataFrame(numeric, index=frame.index, dtype=np.float32)
    for col, codes in schema["categories"].items():
        values = frame[col].astype("string")
        if values.isin([MISSING, UNKNOWN]).any() or {MISSING, UNKNOWN}.intersection(codes):
            raise ValueError("Reserved category")
        known = values.isin(codes) | values.isna()
        X[col] = pd.Categorical(values.where(known, UNKNOWN), categories=codes + [UNKNOWN])
    return X[schema["names"]]


def dataset(frame, schema, *, training=False):
    if training:
        varying = frame.groupby("search_id").target.transform("nunique").gt(1)
        frame = frame.loc[varying]
    X = build_features(frame.drop(columns="target", errors="ignore"), schema)
    return make_ranking_dataset(frame[KEYS], X, frame.target if training else None)
