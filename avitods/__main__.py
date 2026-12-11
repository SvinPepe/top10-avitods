import argparse
import json

from . import pipeline


def main():
    parser = argparse.ArgumentParser(description="Avito search ranking")
    parser.add_argument("stage", choices=["doctor", "baseline"])
    args = parser.parse_args()
    print(json.dumps(getattr(pipeline, args.stage)(), indent=2))


if __name__ == "__main__":
    main()
