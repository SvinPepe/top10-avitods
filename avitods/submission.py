import base64
import hashlib
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

from .config import DATA, KEYS, PACKER, Paths
from .data import validate_keys

COLUMNS = KEYS + ["score"]


def read_csv(path, keys_only=False):
    return pd.read_csv(path, dtype={k: "string" for k in KEYS}, keep_default_na=False,
                       usecols=KEYS if keys_only else None)


def build_submission(template, predictions):
    validate_keys(template)
    validate_keys(predictions)
    if list(predictions.columns) != COLUMNS or len(template) != len(predictions):
        raise ValueError("Invalid submission schema or size")
    result = template[KEYS].merge(predictions, how="left", on=KEYS, validate="one_to_one")
    result["score"] = pd.to_numeric(result.score, errors="raise")
    if pd.api.types.is_float_dtype(result.score):
        # XGBoost emits float32. Serialize the exact value that the packer reads as float64.
        result["score"] = result.score.astype("float64")
    if not np.isfinite(result.score.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Unmatched pair or non-finite score")
    return result


def write_csv(path, predictions, paths=Paths()):
    template = read_csv(paths.data / "sample_submission.csv")
    result = build_submission(template, predictions)
    result.to_csv(path, index=False, mode="x")
    loaded = read_csv(path)
    if not loaded[KEYS].equals(template[KEYS]) or not np.array_equal(loaded.score, result.score):
        raise ValueError("CSV changed scores or keys")


def unpack(path):
    header, fingerprint, encoded = Path(path).read_text(encoding="ascii").splitlines()
    if header != "BOOTCAMP-TOP10-1":
        raise ValueError("Invalid submission header")
    return fingerprint, zlib.decompress(base64.b64decode(encoded, validate=True))


def pack_and_verify(csv_path, paths=Paths(), *, reference=False):
    csv_path = Path(csv_path)
    output = csv_path.with_name("submission-top10.txt")
    test = paths.data / "test.csv.gz"
    keys = read_csv(test, keys_only=True)
    scores = read_csv(csv_path)
    template = read_csv(paths.data / "sample_submission.csv", keys_only=True)
    if not scores[KEYS].equals(template):
        raise ValueError("Incorrect template order")
    frame = build_submission(keys, scores).sort_values(KEYS)
    if paths.data == DATA and len(frame) != 979_632:
        raise ValueError("Unexpected candidate count")
    subprocess.run([sys.executable, str(PACKER), str(csv_path), "--candidates", str(test),
                    "--output", str(output)], check=True, stdout=subprocess.DEVNULL)
    fingerprint, payload = unpack(output)
    digest = hashlib.sha256()
    for search, item in frame[KEYS].itertuples(index=False, name=None):
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode())
    # Rows now follow lexical item order. A stable sort independently resolves ties.
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    dtype = "u1" if sizes.max() <= 256 else "<u2" if sizes.max() <= 65536 else "<u4"
    indices = []
    for group in np.split(frame.score.to_numpy(dtype=float), sizes.cumsum()[:-1]):
        indices.extend(np.argsort(-group, kind="stable")[:10])
    if digest.hexdigest() != fingerprint or np.asarray(indices, dtype=dtype).tobytes() != payload:
        raise ValueError("Fingerprint or top-10 mismatch")
    if paths.data == DATA and len(indices) != 287_393:
        raise ValueError("Unexpected number of positions")
    if reference and (fingerprint, payload) != unpack(paths.data / "packed_sample_submission.csv"):
        raise ValueError("Sample mismatch")
    return {"fingerprint": fingerprint, "positions": len(indices),
            "top10_sha256": hashlib.sha256(payload).hexdigest()}
