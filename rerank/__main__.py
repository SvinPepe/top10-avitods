"""Evaluate temporal splits and/or train and package a local prediction."""
import argparse
import json
import os
from pathlib import Path

# The reduction order matters when passing the linear margin to CatBoost.
# Establish the BLAS thread count before importing NumPy or SciPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"


def main(argv=None):
    from avitods.config import DATA, read_json, save_json
    from . import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "prepare", "all"])
    parser.add_argument("--stages", choices=run.STAGES, nargs="+", default=run.STAGES)
    parser.add_argument("--config", type=Path, default=run.CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory. Existing runs are never overwritten.")
    args = parser.parse_args(argv)
    if len(set(args.stages)) != len(args.stages):
        parser.error("Do not duplicate validation stages")
    spec = read_json(args.config)
    output, data_dir = args.output_dir.resolve(), args.data_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "manifest.json", run.manifest(spec, data_dir))
    if args.action in ("validate", "all"):
        results = [run.evaluate_stage(data_dir, output, stage, spec) for stage in args.stages]
        summary = {"all": run.aggregate(results)}
        later = [(v, r) for v, r in results if r["validation_day"] > 2]
        if later:
            summary["later"] = run.aggregate(later)
        save_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    if args.action in ("prepare", "all"):
        print(json.dumps(run.prepare(data_dir, output, spec), indent=2), flush=True)


if __name__ == "__main__":
    main()
