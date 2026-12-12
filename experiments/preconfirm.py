"""Fixed day 0 -> 2 comparisons. Never freeze or advance a solution."""
import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoost

from avitods.config import KEYS, SEED, Paths, save_json, sha
from avitods.data import frozen, load_train, make_split
from avitods.features import _tokens, dataset, fit_feature_schema
from avitods.metrics import breakdown, diagnostics, evaluate, slices
from avitods.models import catboost
from avitods.pipeline import (
    base_scores, manifest, model_checksum, score_hash, verify_machine,
)

PARENT = "m53-001"
CONTROL = "E11"
TEXT = ("trigram_cover", "trigram_dice", "phrase", "prefix", "number_cover", "conflict")
PRICE = ("distance_rank", "distance_gap", "recent_affinity", "price_iqr",
         "robust_price", "nearby_share")
COLUMNS = {CONTROL: (), "H1": TEXT, "H2": PRICE, "H3": TEXT + PRICE, "H4": ()}


@lru_cache(maxsize=4096)
def _terms(raw):
    words = tuple(_tokens(raw)[0])
    grams = {w[i:i + 3] for word in words for w in ("^" + word + "$",)
             for i in range(len(w) - 2)}
    numbers = set(re.findall(r"\d+", " ".join(words)))
    return words, grams, numbers


def match(query, title):
    q, a, x = _terms(query)
    t, b, y = _terms(title)
    common = len(a & b)
    phrase = bool(q) and any(t[i:i + len(q)] == q for i in range(len(t) - len(q) + 1))
    return (common / max(len(a), 1), 2 * common / max(len(a) + len(b), 1),
            phrase, bool(q) and t[:len(q)] == q,
            len(x & y) / len(x) if x else np.nan, bool(x and y and x.isdisjoint(y)))


def _nearby(prices):
    values = prices.to_numpy()
    known = np.sort(values[np.isfinite(values)])
    if not len(known):
        return np.full(len(prices), np.nan)
    low = np.searchsorted(known, values - np.log(1.1))
    high = np.searchsorted(known, values + np.log(1.1), side="right")
    return np.where(np.isfinite(values), (high - low) / len(known), np.nan)


def extra_features(frame):
    if "target" in frame:
        raise ValueError("Labels are not permitted")
    pairs = zip(frame["query"].fillna(""), frame.title.fillna(""), strict=True)
    values = np.fromiter((match(q, t) for q, t in pairs),
                         dtype=(np.float32, len(TEXT)), count=len(frame))
    _terms.cache_clear()
    result = pd.DataFrame(values, columns=TEXT, index=frame.index)
    distance = frame.price_vs_user_logcat_median_7d.abs().where(frame.price.gt(0))
    groups = distance.groupby(frame.search_id, sort=False)
    result["distance_rank"] = groups.rank(pct=True)
    result["distance_gap"] = distance - groups.transform("min")
    result["recent_affinity"] = np.exp(-distance) * np.exp2(-frame.user_logcat_hours_since_view / 48)
    prices = np.log(frame.price.where(frame.price.gt(0)))
    by_search = prices.groupby(frame.search_id, sort=False)
    spread = by_search.transform("quantile", q=0.75) - by_search.transform("quantile", q=0.25)
    result["price_iqr"] = spread
    result["robust_price"] = (prices - by_search.transform("median")) / spread.clip(lower=0.1)
    result["nearby_share"] = by_search.transform(_nearby)
    return result.astype(np.float32)


def extend(data, extras, variant):
    columns = list(COLUMNS[variant])
    if not columns:
        return data
    if not data.X.index.equals(extras.index):
        raise ValueError("Misaligned extra features")
    X = pd.concat([data.X, extras[columns]], axis=1)
    return replace(data, X=X, feature_names=list(X))


def initial_score(data):
    raw = data.X.pctr.to_numpy(dtype=float)
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("pctr outside probability range")
    probability = raw.clip(1e-4, 1 - 1e-4)
    return np.log(probability / (1 - probability)).astype(np.float32)


def train_model(data, config, variant):
    if variant != "H4":
        return catboost.train_model(data, config)
    pool = catboost.matrix(data)
    pool.set_baseline(initial_score(data))
    model = CatBoost(dict(config["params"], iterations=config["trees"]))
    model.fit(pool)
    if model.get_all_params()["task_type"] != "CPU":
        raise RuntimeError("Unexpected device")
    return model


def predict(model, data, trees, variant):
    # The adapter constructs a new Pool without baseline at inference.
    scores = catboost.predict(model, data, trees)
    return scores + initial_score(data) if variant == "H4" else scores


def paired(values, control):
    if not values.index.equals(control.index) or len(control) < 2:
        raise ValueError("Inconsistent cohorts")
    diff = (values - control).to_numpy()
    if not np.isfinite(diff).all():
        raise ValueError("Invalid per-search scores")
    rng = np.random.default_rng(SEED)
    means = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(20)])
    tail = 2.5 / (len(COLUMNS) - 1)
    return {"delta": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "adjusted": np.percentile(means, [tail, 100 - tail]).tolist(),
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def recommend(results, per_search):
    eligible = [v for v in COLUMNS if v != CONTROL and results[v]["paired"]["adjusted"][0] > 0
                and results[v]["contact_recall"] >= results[CONTROL]["contact_recall"]]
    if not eligible:
        return CONTROL
    best = max(eligible, key=lambda v: results[v]["ndcg"])
    close = []
    for variant in eligible:
        diff = per_search[best] - per_search[variant]
        if diff.mean() <= diff.std(ddof=1) / np.sqrt(len(diff)):
            close.append(variant)
    return min(close, key=lambda v: (len(COLUMNS[v]), v))


def run(run_id, paths=Paths()):
    if not run_id.startswith("preconfirm-"):
        raise ValueError("Use a separate preconfirm-... identifier")
    folder = paths.file("comparison", run_id).parent
    original = frozen(paths, PARENT)
    later = (paths.file("confirm", PARENT), paths.file("holdout"))
    if any(p.exists() or p.with_suffix(".reserved").exists() for p in later):
        raise PermissionError("This study must precede confirmation")
    config, = original["solution"]["components"]
    if (config["id"], config["device"], config["trees"], config["blocks"]) != ("E11", "cpu", 200, "ABC"):
        raise ValueError("Unexpected frozen configuration")
    report = manifest("select", paths, run_id)
    verify_machine(report, original)
    report.update(stage="preconfirm", access_stage="select", parent=PARENT, parent_id=original["solution_id"],
                  parent_sha256=sha(paths.file("select", PARENT)), config=config,
                  script_sha256=sha(Path(__file__)),
                  protocol_sha256=sha(Path(__file__).with_name("HYPOTHESES.md")),
                  results={}, complete=False)
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "comparison.json"
    save_json(target, report)
    train, val = make_split(load_train("select", run_id, paths), "select")
    print("Day 0 and day 2 rows:", len(train), len(val), flush=True)
    base = base_scores(val, paths)
    masks = slices(val, base.index)
    digit = val["query"].str.contains(r"\d", na=False).groupby(val.search_id).any().loc[base.index]
    masks.update(digits=digit, no_digits=~digit)
    schema = fit_feature_schema(train.drop(columns="target"), config)
    if schema != original["schemas"]["ABC"]:
        raise ValueError("Training schema changed")
    learn = dataset(train, schema, training=True)
    test = dataset(val.drop(columns="target"), schema)
    per_search = pd.DataFrame({"pctr": base})
    for variant in COLUMNS:
        if variant == "H1":
            train_extras = extra_features(train.loc[learn.X.index].drop(columns="target"))
            val_extras = extra_features(val.drop(columns="target"))
        a, b = learn, test
        if COLUMNS[variant]:
            a = extend(learn, train_extras, variant)
            b = extend(test, val_extras, variant)
        current = dict(config, trees=300) if variant == CONTROL else config
        print("Fitting", variant, current["trees"], flush=True)
        start = perf_counter()
        model = train_model(a, current, variant)
        trained = perf_counter()
        scores = predict(model, b, config["trees"], variant)
        predicted = perf_counter()
        checksum = score_hash(scores)
        if variant == CONTROL and checksum != original["official"]["prediction_sha256"]:
            raise RuntimeError("Failed to reproduce m53-001 scores")
        _, values = evaluate(b.keys, val.target, scores)
        if variant == CONTROL and abs(values.mean() - original["official"]["ndcg"]) > 1e-12:
            raise RuntimeError("Failed to reproduce m53-001 NDCG")
        row = diagnostics(val, scores, values, base, masks)
        per_search[variant] = values
        row.update(features=COLUMNS[variant], trained_trees=current["trees"],
                   fit_seconds=trained - start, predict_seconds=predicted - trained,
                   model_sha256=model_checksum(model, "catboost"), prediction_sha256=checksum,
                   paired=paired(values, per_search[CONTROL]),
                   vs_control=breakdown(values, per_search[CONTROL], masks))
        report["results"][variant] = row
        print(variant, row["ndcg"], row["paired"], row["contact_recall"], flush=True)
        save_json(target, report)
        del model
    if sha(paths.file("select", PARENT)) != report["parent_sha256"]:
        raise RuntimeError("Original solution changed")
    csv = folder / "per_search.csv"
    per_search.to_csv(csv, index_label="search_id", mode="x")
    report.update(recommendation=recommend(report["results"], per_search), complete=True,
                  per_search_sha256=sha(csv))
    save_json(target, report)
    print("Study recommendation:", report["recommendation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    run(parser.parse_args().run_id)
