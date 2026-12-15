"""Recheck the day-2 i_vocab hypothesis on fixed temporal splits."""
import os
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "4"

import argparse
from array import array
from collections import Counter
from pathlib import Path

from catboost import CatBoost, Pool
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from avitods.config import DATA, ROOT, EXPECTED, KEYS, read_json, save_json
from avitods.data import SPLITS, _read, make_split
from avitods.features import fit_feature_schema
from avitods.metrics import evaluate, diagnostics, slices
from experiments import component
from experiments.preconfirm import initial_score
from rerank.context import tokenize
from rerank.linear import ConditionalLogit
from rerank.model import normalized_gain, tree_features, linear_features
from rerank.run import paired, CONTROL, CONFIG, score_hash


def terms(query, title):
    words = {w for w in tokenize(title) if len(w) > 2 and not w.isdecimal()}
    others = words.difference(tokenize(query))
    return sorted({w[:5] for w in words} | {"!" + w[:4] for w in others})


def matrix(raw, vocab=None):
    if "target" in raw:
        raise ValueError("Unlabelled features required")
    def rows():
        return (terms(q, t) for q, t in zip(raw["query"].fillna(""), raw.title.fillna("")))
    if vocab is None:
        counts = Counter(k for row in rows() for k in row)
        vocab = {k: i for i, k in enumerate(k for k, count in counts.items() if count >= 40)}
    indices, pointers = array("i"), [0]
    for row in rows():
        indices.extend(vocab[k] for k in row if k in vocab)
        pointers.append(len(indices))
    return csr_matrix((np.ones(len(indices)), np.asarray(indices), pointers),
                      shape=(len(raw), len(vocab))), vocab


def correction(x, gain, sizes, margin):
    if not x.shape[1]:
        return np.zeros(0)
    starts = sizes.cumsum() - sizes
    groups = np.repeat(np.arange(len(sizes)), sizes)
    mass = np.add.reduceat(gain, starts)

    def loss(w):
        pred = margin + x @ w
        exp = np.exp(pred.clip(-40, 40))
        denom = np.add.reduceat(exp, starts)
        return (mass @ np.log(denom) - pred @ gain + 25 * (w @ w),
                x.T @ ((mass / denom)[groups] * exp - gain) + 50 * w)

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 40, "ftol": 1e-8})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def historical(raw, design, interactions):
    # Match the exact feature order (including repeated terms) of the trial.
    end = "seen_high" if interactions else "similar_price"
    frame = design.loc[:, :end].copy()
    # The prototype rounded counts and standardized cosine to float32
    # before applying log and the interactions respectively.
    for col in ("title_freq", "price_freq"):
        frame[col] = np.log(np.rint(np.exp(frame[col].to_numpy(dtype="f"))))
    def numbers(s):
        return {w for w in tokenize(s) if w.isdecimal()}
    extra = np.fromiter((len(numbers(t) - numbers(q)) for q, t in
                         zip(raw["query"].fillna(""), raw.title.fillna(""))), dtype="f")
    def before(name, new, values):
        frame.insert(frame.columns.get_loc(name), new, values)
    before("punctuation", "extra_numbers", extra)
    if interactions:
        q = frame.local.clip(-2, 3)
        frame["qp"] = q * frame.p_z.clip(-2, 3)
        frame["q2"] = q ** 2
        frame["q_age"] = q * frame.age_rank
        before("tilt", "close", frame.dist_cat)
        before("pop_high", "hi_age", frame.age_high)
        before("pop_high", "p_high", frame.p_z.clip(-2, 3) * frame.logit_high.ne(0))
        frame["click"] = frame.p_age
    return frame


def original_logit(train, test, sizes, gain, offsets):
    mean, scale = train.mean(), train.std().clip(0.05)
    def prepare(frame):
        return np.ascontiguousarray(((frame - mean) / scale).clip(-5, 5).to_numpy(), dtype="f")
    x = prepare(train)
    starts = sizes.cumsum() - sizes
    groups = np.repeat(np.arange(len(sizes)), sizes)
    mass = np.add.reduceat(gain, starts)
    total = gain.sum()
    def loss(w):
        margin = offsets[0] + x @ w.astype("f")
        exp = np.exp(margin.astype(float).clip(-40, 40))
        denom = np.add.reduceat(exp, starts)
        value = (mass @ np.log(denom) - gain @ margin) / total + 0.015 * (w @ w)
        grad = ((mass / denom)[groups] * exp - gain) / total
        return value, (x.T @ grad.astype("f")).astype(float) + 0.03 * w
    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 120, "ftol": 1e-10, "gtol": 1e-5})
    if not fit.success:
        raise RuntimeError(fit.message)
    w = fit.x.astype("f")
    return offsets[0] + x @ w, offsets[1] + prepare(test) @ w


def prepare(stage):
    days, day = SPLITS[stage]
    tr, va = make_split(_read(DATA / "train.csv.gz", (*days, day), True), stage)
    config = read_json(CONTROL)["component"]
    schema = fit_feature_schema(tr.drop(columns="target"), config)
    for training, frame in [(True, tr), (False, va)]:
        d = component.make_dataset(frame if training else frame.drop(columns="target"),
                                   schema, config, training=training)
        rows = frame.loc[d.X.index]
        x = tree_features(d)
        yield rows, d, x, linear_features(rows.drop(columns="target"), d, x)


def predict(training, validation):
    raw, a, trees, linear = training
    other, b, valid, test = validation
    if "target" in raw or "target" in other or b.y is not None:
        raise ValueError("Labels only allowed on the training dataset")
    sizes = a.group_sizes
    y = normalized_gain(a.y, sizes)
    offsets = initial_score(a), initial_score(b)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    def boosted(spec, baseline):
        learn = Pool(trees, label=y, group_id=groups, baseline=baseline, thread_count=4)
        pool = Pool(valid, thread_count=4)
        preds = []
        for seed in spec["seeds"]:
            print("Fitting", spec["run_id"], seed, flush=True)
            model = CatBoost(dict(spec["params"], random_seed=seed)).fit(learn)
            preds.append(model.predict(pool, thread_count=4))
        return np.mean(preds, axis=0)
    x, vocab = matrix(raw)
    t, _ = matrix(other, vocab)
    print("Vocabulary size", len(vocab), flush=True)
    def historical_fit(interactions):
        return original_logit(historical(raw, linear, interactions),
                              historical(other, test, interactions), sizes, y, offsets)
    margin, _ = historical_fit(False)
    add = t @ correction(x, y, sizes, margin)
    _, pred = historical_fit(True)
    independent = read_json(ROOT / "configs/slate-01.json")
    parent = 0.5 * (offsets[1] + boosted(independent, offsets[0]) + pred)
    spec = read_json(CONFIG)
    logit = ConditionalLogit.fit(linear, sizes, y, offsets[0], spec["penalty"])
    fitted = logit.predict(linear)
    base = offsets[0] + 0.5 * fitted
    slate = offsets[1] + 0.5 * logit.predict(test) + boosted(spec, base)
    direct = t @ correction(x, y, sizes, offsets[0] + fitted)
    return len(vocab), {"parent": parent, "i_vocab": parent + 0.5 * add,
                        "slate": slate, "transfer": slate + 0.5 * add,
                        "direct": slate + 0.5 * direct}


def run(stage, output, data):
    train, valid = data
    days, day = SPLITS[stage]
    frame = valid[0]
    if set(train[0].day) != set(days) or set(frame.day) != {day} or max(days) + 2 > day:
        raise ValueError("Invalid temporal split")
    def blind(part):
        return (part[0].drop(columns="target"), *part[1:])
    size, scores = predict(blind(train), blind(valid))
    _, baseline = evaluate(frame[KEYS], frame.target, frame.pctr)
    assert len(baseline) == EXPECTED[day]
    masks = slices(frame, baseline.index)
    report = dict(train_days=days, day=day, vocabulary=size, metrics={})
    values = pd.DataFrame(index=baseline.index)
    for name, score in scores.items():
        _, per = evaluate(frame[KEYS], frame.target, score)
        values[name] = per
        result = diagnostics(frame, score, per, baseline, masks)
        result["prediction_sha256"] = score_hash(score)
        report["metrics"][name] = result
        print(day, name, result["ndcg"], result["contact_recall"], flush=True)
    reference = read_json(ROOT / "reports/slate-02" / (stage + ".json"))["metrics"]["ensemble"]
    if abs(values.slate.mean() - reference["ndcg"]) > 1e-12:
        raise RuntimeError("Control changed")
    for name, result in report["metrics"].items():
        result["vs_slate"] = paired(values[name], values.slate)
    report["vocab_effect"] = paired(values.i_vocab, values.parent)
    values.to_csv(output / f"{stage}.csv.gz", mode="x")
    save_json(output / f"{stage}.json", report)
    return values


def summarize(frames):
    values = pd.concat(frames, verify_integrity=True)
    return dict(searches=len(values), ndcg=values.mean().to_dict(),
                vocab_effect=paired(values.i_vocab, values.parent),
                vs_slate={k: paired(values[k], values.slate) for k in values if k != "slate"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frames = [run(stage, args.output_dir, prepare(stage)) for stage in ("confirm", "holdout")]
    save_json(args.output_dir / "summary.json", summarize(frames))
