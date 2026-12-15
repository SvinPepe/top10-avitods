"""Train, evaluate against the frozen solution, and verify a local package."""
import platform
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import catboost
import numpy as np
import pandas as pd
import scipy

from avitods.config import (
    DATA, EXPECTED, KEYS, ROOT, component_code, digest, git_state, inputs,
    read_json, save_json, sha,
)
from avitods.data import SPLITS, _read, make_split
from avitods.features import fit_feature_schema
from avitods.metrics import diagnostics, evaluate, slices
from avitods.pipeline import score_hash
from avitods.submission import pack_and_verify, write_csv
from experiments import component
from .model import Ranker
from .peers import PeerRanker


CONTROL = ROOT / "configs" / "formula-leader-04.json"
CONFIG = ROOT / "configs" / "slate-02.json"
STAGES = ("select", "confirm", "holdout")


def manifest(spec, data_dir):
    try:
        state = git_state()
    except (FileNotFoundError, subprocess.CalledProcessError):
        state = None
    return {
        "config": spec, "config_sha256": digest(spec),
        "git": state, "command": sys.orig_argv,
        "inputs": inputs(SimpleNamespace(data=data_dir)),
        "baseline_config_sha256": sha(CONFIG if spec.get("peers") else CONTROL),
        "feature_config_sha256": sha(CONTROL), "component_sha256": component_code(),
        "sources": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "libraries": {m.__name__: m.__version__
                                      for m in (np, pd, scipy, catboost)}},
    }


def paired(values, control):
    """Paired bootstrap at search level. Use the same sample for both methods."""
    if not values.index.equals(control.index) or values.empty:
        raise ValueError("Different or empty cohorts")
    diff = (values - control).to_numpy()
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1)
                            for _ in range(20)])
    return {"delta": float(diff.mean()), "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}


def train_models(train, spec, *, compare):
    config = read_json(CONTROL)["component"]
    raw = train.drop(columns="target")
    schema = fit_feature_schema(raw, config)
    learn = component.make_dataset(train, schema, config, training=True)
    if spec.get("peers"):
        reference = read_json(CONFIG) if compare else None
        return schema, None, PeerRanker.fit(raw, learn, spec, reference)
    baseline = component.fit(learn, config) if compare else None
    ranker = Ranker.fit(raw.loc[learn.X.index], learn, spec)
    return schema, baseline, ranker


def predict_models(raw, fitted):
    if "target" in raw:
        raise ValueError("Scoring input must not have labels")
    schema, baseline, ranker = fitted
    config = read_json(CONTROL)["component"]
    data = component.make_dataset(raw, schema, config)
    if not data.keys.equals(raw[KEYS]):
        raise ValueError("Prediction order mismatch")
    result = ranker.predict(raw, data)
    if baseline is not None:
        result["formula-leader-04"] = component.predict(baseline, data, config)
    return result


def evaluate_stage(data_dir, output, stage, spec):
    days, day = SPLITS[stage]
    if stage not in STAGES or max(days) + 2 > day:
        raise ValueError("Expected a temporal split with a full-day gap")
    frame = _read(data_dir / "train.csv.gz", (*days, day), True)
    train, valid = make_split(frame, stage)
    del frame
    print(f"{stage}: {days} -> {day}, training on {len(train):,} rows", flush=True)
    fitted = train_models(train, spec, compare=True)
    del train
    print(f"{stage}: scoring all {len(valid):,} candidates", flush=True)
    scores = predict_models(valid.drop(columns="target"), fitted)
    _, pctr = evaluate(valid[KEYS], valid.target, valid.pctr)
    masks = slices(valid, pctr.index)
    values = pd.DataFrame({"pctr": pctr})
    report = {"train_days": days, "validation_day": day, "rows": len(valid), "metrics": {}}
    for name, score in scores.items():
        _, per_query = evaluate(valid[KEYS], valid.target, score)
        summary = diagnostics(valid, score, per_query, pctr, masks)
        summary["prediction_sha256"] = score_hash(score)
        report["metrics"][name] = summary
        values[name] = per_query
    control_name = "slate-02" if spec.get("peers") else "formula-leader-04"
    report["control"] = control_name
    baseline = values[control_name]
    if data_dir == DATA:
        if spec.get("peers"):
            frozen = read_json(ROOT / "reports" / "slate-02" / f"{stage}.json")
            ref = frozen["metrics"]["ensemble"]
            if report["metrics"][control_name]["prediction_sha256"] != ref["prediction_sha256"]:
                raise RuntimeError("slate-02 prediction hash differs from reference")
            expected = ref["ndcg"]
        else:
            expected = read_json(CONTROL)["reference"][f"{stage}_ndcg"]
        if len(values) != EXPECTED[day] or abs(baseline.mean() - expected) > 1e-12:
            raise RuntimeError("Failed to reproduce the original control")
    for name, metrics in report["metrics"].items():
        metrics["vs_control"] = paired(values[name], baseline)
    values.to_csv(output / f"{stage}-per-search.csv.gz", mode="x")
    save_json(output / f"{stage}.json", report)
    print(f"{stage}: control={baseline.mean():.9f} ensemble={values.ensemble.mean():.9f}",
          flush=True)
    return values, report


def aggregate(results):
    values = pd.concat([v for v, _ in results], verify_integrity=True)
    control = values[results[0][1]["control"]]
    return {"days": [r["validation_day"] for _, r in results],
            "searches": len(values), "ndcg": values.mean().to_dict(),
            "vs_control": paired(values.ensemble, control)}


def prepare(data_dir, output, spec):
    days = SPLITS["train"][0]
    train = _read(data_dir / "train.csv.gz", days, True)
    print(f"Training on days {days}, {len(train):,} rows", flush=True)
    fitted = train_models(train, spec, compare=False)
    del train
    raw = _read(data_dir / "test.csv.gz", range(8, 13), False)
    print(f"Scoring {len(raw):,} candidates", flush=True)
    scores = predict_models(raw, fitted)
    predictions = raw[KEYS].assign(score=scores["ensemble"])
    del raw, fitted, scores
    csv_path = output / "submission.csv"
    paths = SimpleNamespace(data=data_dir)
    write_csv(csv_path, predictions, paths)
    packed = pack_and_verify(csv_path, paths)
    if data_dir == DATA:
        reference = read_json(CONTROL)["reference"]
        if any(packed[k] != reference[k] for k in ("fingerprint", "positions")):
            raise RuntimeError("Unexpected test fingerprint or size")
    report = {"train_days": days, "rows": len(predictions),
              "submission_sha256": sha(csv_path), "packed": packed}
    save_json(output / "pack.json", report)
    return report
