import argparse
import json

from . import pipeline


def main():
    parser = argparse.ArgumentParser(description="Avito search ranking")
    parser.add_argument("stage", choices=["doctor"])
    parser.parse_args()
    print(json.dumps(pipeline.doctor(), indent=2))


if __name__ == "__main__":
    main()
