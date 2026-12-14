"""Standalone reproducible training, validation and submission script without SQLite state."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from avitods.config import DATA, KEYS, read_json, sha
from avitods.data import SPLITS, _read, make_split
from avitods.features import fit_feature_schema
from avitods.metrics import diagnostics, evaluate, slices
from avitods.submission import pack_and_verify, write_csv
from experiments.component import fit, make_dataset, predict

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "formula-leader-04.json"


def evaluate_stage(data_dir, stage, config):
    """Evaluate the fixed solution on a single temporal split without mutating outputs/."""
    train_days, val_day = SPLITS[stage]
    frame = _read(Path(data_dir) / "train.csv.gz", (*train_days, val_day), True)
    train, val = make_split(frame, stage)
    schema = fit_feature_schema(train.drop(columns="target"), config)
    start = perf_counter()
    model = fit(make_dataset(train, schema, config, training=True), config)
    fit_seconds = perf_counter() - start
    test = make_dataset(val, schema, config)
    pred_start = perf_counter()
    scores = predict(model, test, config)
    predict_seconds = perf_counter() - pred_start
    _, base = evaluate(val[KEYS], val.target, val.pctr)
    _, values = evaluate(test.keys, val.target, scores)
    summary = diagnostics(val, scores, values, base, slices(val, base.index))
    return {
        "stage": stage,
        "ndcg": summary["ndcg"],
        "E0": summary["E0"],
        "delta": summary["delta"],
        "contact_recall": summary["contact_recall"],
        "searches": summary["searches"],
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }


def train_and_pack(data_dir, output_dir, config, *, overwrite=False):
    """Train on days 0-4, score test.csv.gz and pack submission-top10.txt."""
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "submission.csv"
    top10_path = output_dir / "submission-top10.txt"
    for target in (csv_path, top10_path):
        if target.exists():
            if not overwrite:
                raise FileExistsError(f"Destination already exists: {target}")
            target.unlink()

    train = _read(data_dir / "train.csv.gz", SPLITS["train"][0], True)
    schema = fit_feature_schema(train.drop(columns="target"), config)
    start = perf_counter()
    model = fit(make_dataset(train, schema, config, training=True), config)
    fit_seconds = perf_counter() - start

    test_frame = _read(data_dir / "test.csv.gz", range(8, 13), False)
    test_data = make_dataset(test_frame, schema, config)
    pred_start = perf_counter()
    scores = predict(model, test_data, config)
    predict_seconds = perf_counter() - pred_start

    data_paths = SimpleNamespace(data=data_dir)
    predictions = test_data.keys.assign(score=scores)
    write_csv(csv_path, predictions, data_paths)
    packed = pack_and_verify(csv_path, data_paths)
    return {
        "rows": len(predictions),
        "submission": str(csv_path),
        "submission_sha256": sha(csv_path),
        "top10": str(top10_path),
        "packed": packed,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--validate", action="store_true",
                        help="Also evaluate days 2, 3 and 4 from scratch")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing submission.csv and submission-top10.txt")
    args = parser.parse_args(argv)

    spec = read_json(args.config)
    config = spec["component"]
    result = {"run_id": spec["run_id"], "idea_id": spec["idea_id"]}
    if args.validate:
        result["validation"] = [evaluate_stage(args.data_dir, stage, config)
                                for stage in ("select", "confirm", "holdout")]
    result["submission"] = train_and_pack(
        args.data_dir, args.output_dir, config, overwrite=args.overwrite
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
