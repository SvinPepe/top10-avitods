import argparse
import json

from . import pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Avito search ranking")
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("doctor", "benchmark", "baseline"):
        commands.add_parser(name)
    for name in ("select", "confirm", "holdout", "reproduce", "train", "predict", "pack"):
        commands.add_parser(name).add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if args.stage in ("confirm", "holdout", "reproduce"):
        report = pipeline.validate(args.stage, args.run_id)
    elif hasattr(args, "run_id"):
        report = getattr(pipeline, args.stage)(args.run_id)
    else:
        report = getattr(pipeline, args.stage)()
    if args.stage != "doctor":
        if isinstance(report.get("official"), dict):
            report.update(report["official"])
        fields = ("stage", "run_id", "solution_id", "passed", "reason", "difference",
                  "review_slices", "ndcg", "delta", "E0", "searches", "rows", "packed",
                  "available", "excluded")
        report = {key: report[key] for key in fields if key in report}
    print(json.dumps(report, indent=2))
    if report.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
