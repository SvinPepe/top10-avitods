"""Compare selected alternatives on day 4 or train them for the Stepik test set."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from avitods.config import DATA, KEYS, PACKER, ROOT, read_json, save_json, sha
from avitods.data import SPLITS, _read, make_split
from avitods.features import fit_feature_schema
from avitods.metrics import diagnostics, evaluate, slices
from avitods.submission import pack_and_verify, read_csv, write_csv
from experiments import component, esci, lgb_offset

SEED_VARIANTS = ("cat43", "cat44", "seed_rank", "seed_raw")
LIGHT_VARIANTS = ("lightgbm", "cat_lgb_3_1")
ESCI_VARIANTS = ("esci", "cat_esci_3_1", "cat_esci_1_1")
VARIANTS = ("cat42", *SEED_VARIANTS, *LIGHT_VARIANTS, *ESCI_VARIANTS, "cat_ab")


def all_scores(train, candidates, spec, variants, baseline=None):
    config = spec["component"]
    schema = fit_feature_schema(train.drop(columns="target"), config)
    target = component.make_dataset(candidates, schema, config)
    learn = component.make_dataset(train, schema, config, training=True)
    control = None
    if variants.intersection(("cat42", "seed_rank", "seed_raw", "cat_lgb_3_1",
                              "cat_esci_3_1", "cat_esci_1_1")):
        if baseline is None:
            control = component.predict(component.fit(learn, config), target, config)
        else:
            previous = read_csv(baseline).set_index(KEYS).score.sort_index()
            expected = target.keys.set_index(KEYS).index
            if not previous.index.equals(expected):
                raise ValueError("Baseline CSV does not match the current candidate keys")
            control = previous.to_numpy()
        yield target.keys, "cat42", control

    if variants.intersection(SEED_VARIANTS):
        ensemble = variants.intersection(("seed_rank", "seed_raw"))
        scores = [control]
        for seed in esci.SEEDS[1:]:
            name = f"cat{seed}"
            if name not in variants and not ensemble:
                continue
            model = esci.fit_seed(learn, config, seed)
            prediction = component.predict(model, target, config)
            scores.append(prediction)
            if name in variants:
                yield target.keys, name, prediction
        if "seed_rank" in variants:
            yield target.keys, "seed_rank", esci.rank_blend(target.keys, scores, (1, 1, 1))
        if "seed_raw" in variants:
            yield target.keys, "seed_raw", np.mean(scores, axis=0)

    if variants.intersection(LIGHT_VARIANTS):
        light = lgb_offset.predict(lgb_offset.fit(learn), target)
        if "lightgbm" in variants:
            yield target.keys, "lightgbm", light
        if "cat_lgb_3_1" in variants:
            yield target.keys, "cat_lgb_3_1", lgb_offset.blend(target.keys, control, light)

    if "cat_ab" in variants:
        # Drop history block C while keeping the eight engineered features,
        # including distance to the user's historical category median price.
        reduced = dict(config, blocks="AB")
        columns = fit_feature_schema(train.drop(columns="target"), reduced)["names"] + config["features"]
        reduced_train = replace(learn, X=learn.X[columns], feature_names=columns)
        reduced_target = replace(target, X=target.X[columns], feature_names=columns)
        yield target.keys, "cat_ab", component.predict(
            component.fit(reduced_train, reduced), reduced_target, reduced)
        del reduced_train, reduced_target
    del learn

    if variants.intersection(ESCI_VARIANTS):
        full = component.make_dataset(train, schema, config)
        full = replace(full, y=train.loc[full.X.index, "target"].to_numpy())
        model, contact_fraction = esci.fit_multiclass(full, config)
        del full
        expected = esci.predict_expected(model, target, config["trees"], contact_fraction)
        if "esci" in variants:
            yield target.keys, "esci", expected
        for name, weights in (("cat_esci_3_1", (3, 1)), ("cat_esci_1_1", (1, 1))):
            if name in variants:
                yield target.keys, name, esci.rank_blend(target.keys, [control, expected], weights)


def evaluate_day4(train, candidates, spec, variants, output):
    _, pctr = evaluate(candidates[KEYS], candidates.target, candidates.pctr)
    masks = slices(candidates, pctr.index)
    report = {"pctr": diagnostics(candidates, candidates.pctr, pctr, pctr, masks)}
    for keys, name, predictions in all_scores(train, candidates, spec, variants | {"cat42"}):
        _, values = evaluate(keys, candidates.target, predictions)
        if name == "cat42":
            control = values
        summary = diagnostics(candidates, predictions, values, pctr, masks)
        difference = (values - control).to_numpy()
        rng = np.random.default_rng(42)
        bootstrap = np.concatenate([
            rng.choice(difference, (100, len(difference))).mean(axis=1) for _ in range(20)
        ])
        summary["delta_cat"] = float(difference.mean())
        summary["ci95_cat"] = np.percentile(bootstrap, (2.5, 97.5)).tolist()
        report[name] = summary
        save_json(output / "day4.json", {
            "train_days": SPLITS["holdout"][0], "validation_day": SPLITS["holdout"][1],
            "metrics": report,
        })
        print(name, summary["ndcg"], summary["contact_recall"], flush=True)


def prepare(train, candidates, spec, variants, output, baseline):
    for keys, name, predictions in all_scores(train, candidates, spec, variants, baseline):
        if name not in variants:
            continue
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / "submission.csv"
        write_csv(csv_path, keys.assign(score=predictions))
        packed = pack_and_verify(csv_path)
        save_json(folder / "pack.json", dict(packed, model=name, training_days=SPLITS["train"][0]))
        print(name, packed["top10_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "prepare"))
    parser.add_argument("variants", choices=VARIANTS, nargs="+")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-csv", type=Path, help="Reuse the exact frozen test predictions")
    args = parser.parse_args()
    if args.baseline_csv and args.mode != "prepare":
        parser.error("--baseline-csv is for prepare only")
    variants = set(args.variants)
    output = args.output_dir
    spec = read_json(ROOT / "configs" / "formula-leader-04.json")
    if args.mode == "compare":
        days, day = SPLITS["holdout"]
        train, candidates = make_split(_read(DATA / "train.csv.gz", (*days, day), True), "holdout")
        evaluate_day4(train, candidates, spec, variants, output)
    else:
        if not PACKER.is_file():
            parser.error(f"Missing the official packer: {PACKER}")
        if args.baseline_csv and (not args.baseline_csv.is_file()
                                  or sha(args.baseline_csv) != spec["reference"]["submission_sha256"]):
            parser.error("Baseline CSV does not match the frozen submission")
        for name in variants:
            folder = output / name
            if (folder / "submission.csv").exists() or (folder / "submission-top10.txt").exists():
                parser.error(f"Output already exists: {folder}")
        train = _read(DATA / "train.csv.gz", SPLITS["train"][0], True)
        candidates = _read(DATA / "test.csv.gz", range(8, 13), False)
        prepare(train, candidates, spec, variants, output, args.baseline_csv)


if __name__ == "__main__":
    main()
