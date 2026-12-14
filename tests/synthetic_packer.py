"""Independent packer for synthetic integration tests."""
import argparse
import base64
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import zlib

import pandas as pd


def pack_submission(frame):
    groups = defaultdict(list)
    for search, item, score in frame[["search_id", "item_id", "score"]].itertuples(
            index=False, name=None):
        groups[search].append((item, float(score)))

    largest = max(map(len, groups.values()))
    width = 1 if largest <= 256 else 2 if largest <= 65536 else 4
    fingerprint = hashlib.sha256()
    payload = bytearray()
    for search, items in sorted(groups.items()):
        lexical = sorted(items)
        for item, _ in lexical:
            fingerprint.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
        ordered = sorted(enumerate(lexical), key=lambda entry: -entry[1][1])
        for position, _ in ordered[:10]:
            payload.extend(position.to_bytes(width, "little"))
    encoded = base64.b64encode(zlib.compress(payload)).decode("ascii")
    return f"BOOTCAMP-TOP10-1\n{fingerprint.hexdigest()}\n{encoded}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    keys = ["search_id", "item_id"]
    candidates = pd.read_csv(args.candidates, usecols=keys, dtype=str, keep_default_na=False)
    with args.submission.open(encoding="utf-8", newline="") as stream:
        predictions = pd.DataFrame(csv.DictReader(stream))
    matched = candidates.merge(predictions[keys], on=keys, validate="one_to_one")
    if len(matched) != len(candidates) or len(matched) != len(predictions):
        raise ValueError("Candidate keys do not match")
    with args.output.open("x", encoding="ascii") as stream:
        stream.write(pack_submission(predictions))


if __name__ == "__main__":
    main()
