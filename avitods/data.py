"""Read only the time slices allowed by the current stage."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import KEYS, Paths, component_code, digest, inputs, read_json

SPLITS = {
    "baseline": ((), 2), "benchmark": ((0,), None),
    "select": ((0,), 2), "confirm": ((0, 1), 3),
    "holdout": ((0, 1, 2), 4), "reproduce": ((0, 1, 2), 4),
    "train": ((0, 1, 2, 3, 4), None),
}
TEXT = ["category", "location_id", "query", "title"]
NUMBERS = [
    "price", "item_age_days", "pctr", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def validate_keys(frame):
    keys = frame[KEYS]
    if keys.empty or keys.isna().any().any() or keys.eq("").any().any():
        raise ValueError("Missing candidate key")
    if any(not pd.api.types.is_string_dtype(keys[k]) for k in KEYS):
        raise ValueError("Expected string keys")
    if keys.duplicated().any():
        raise ValueError("Duplicate candidate key")


def _convert_chunk(frame, labelled):
    for col in TEXT:
        frame[col] = frame[col].replace("", pd.NA)
    for col in ["day", *NUMBERS, *(["target"] if labelled else [])]:
        raw = frame[col].replace("", pd.NA)
        if col in ("user_known", "user_history_present"):
            raw = raw.replace({"True": "1", "False": "0"})
        frame[col] = pd.to_numeric(raw).to_numpy(dtype=np.float64, na_value=np.nan)
    return frame


def _read(path, days, labelled):
    cols = KEYS + ["day"] + TEXT + NUMBERS + (["target"] if labelled else [])
    parts = []
    allowed = {str(day) for day in days}
    # Keep raw strings until the day mask has been applied, even across chunk boundaries.
    with pd.read_csv(path, usecols=cols, dtype="string", keep_default_na=False,
                     chunksize=100_000) as chunks:
        for chunk in chunks:
            mask = chunk.day.isin(allowed)
            if not labelled and not mask.all():
                raise ValueError("Unexpected test day")
            if mask.any():
                parts.append(_convert_chunk(chunk.loc[mask].copy(), labelled))
    if not parts:
        raise ValueError("Empty time slice")
    frame = pd.concat(parts, ignore_index=True)
    del parts
    validate_keys(frame)
    if not np.isfinite(frame.pctr).all():
        raise ValueError("Invalid pctr")
    if labelled and not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Invalid target")
    if set(frame.day) != set(days):
        raise ValueError("Incomplete time slice")
    if frame.groupby("search_id").day.nunique().gt(1).any():
        raise ValueError("Search spans multiple days")
    return frame.sort_values(KEYS, ignore_index=True)


CHAIN = ("select", "confirm", "holdout", "reproduce", "train", "predict", "pack")


def same_inputs(recorded, current):
    if recorded.get("code") != current["code"]:
        from experiments.compatibility import LEGACY_CODE
        if current["code"] not in LEGACY_CODE or LEGACY_CODE[current["code"]] != recorded.get("code"):
            return False
    return all(recorded.get(k) == v for k, v in current.items() if k != "code")


def frozen(paths, run_id, *, inference=False):
    record = read_json(paths.file("select", run_id))
    spec = record["solution"]
    if (record["run_id"] != run_id or record["stage"] != "select" or not record["passed"]
            or digest(spec) != record["solution_id"]):
        raise PermissionError("Changed solution or run")
    current = inputs(paths, include_train=not inference)
    for name, value in current.items():
        if name != "code" and spec["inputs"].get(name) != value:
            raise PermissionError(f"Changed input: {name}")
    if any("trained_trees" in c for c in spec["components"]):
        current["research_component"] = component_code()
        if spec["inputs"].get("code") != current["code"]:
            raise PermissionError("Changed input: code")
    if not same_inputs(spec["inputs"], current):
        raise PermissionError("Changed input: code or research component")
    return record


def checked_report(paths, stage, solution):
    record = read_json(paths.file(stage, solution["run_id"]))
    if (record["solution_id"] != solution["solution_id"] or record["stage"] != stage
            or record["run_id"] != solution["run_id"]):
        raise PermissionError("Mismatched stage, solution or run")
    return record


def authorize(stage, run_id, paths):
    if stage == "select":
        bench = read_json(paths.file("benchmark"))
        if not same_inputs(bench["inputs"], inputs(paths)) or not bench["available"]:
            raise PermissionError("Missing or obsolete resource checks")
        if paths.file(stage, run_id).exists():
            raise PermissionError("Run already frozen")
        return bench
    if stage not in CHAIN:
        raise PermissionError("Unknown stage")
    solution = frozen(paths, run_id, inference=stage in ("predict", "pack"))
    for previous in CHAIN[1:CHAIN.index(stage)]:
        if not checked_report(paths, previous, solution)["passed"]:
            raise PermissionError(f"Failed prerequisite: {previous}")
    return solution


def reserve(path, identity):
    # Exclusive creation precedes the first row read. Never recycle interrupted reservations.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.with_suffix(".reserved").open("x", encoding="ascii") as stream:
            stream.write(identity)
    except FileExistsError as error:
        raise PermissionError(f"Reserved or interrupted stage, inspect {path}") from error


def load_train(stage, run_id, paths=Paths()):
    if stage not in SPLITS:
        raise PermissionError("Unknown stage")
    if stage not in ("benchmark", "baseline"):
        record = authorize(stage, run_id, paths)
        if stage in ("holdout", "reproduce", "confirm"):
            path = paths.file(stage, run_id)
            if path.exists():
                raise PermissionError("Already evaluated")
            reserve(path, record["solution_id"])
    train, val = SPLITS[stage]
    return _read(paths.data / "train.csv.gz", (*train, val) if val else train, True)


def load_test(paths=Paths()):
    return _read(paths.data / "test.csv.gz", range(8, 13), False)


def make_split(frame, stage):
    train, val = SPLITS[stage]
    expected = set(train) | ({val} if val is not None else set())
    if set(frame.day) != expected or frame.groupby("search_id").day.nunique().gt(1).any():
        raise ValueError("Invalid split")
    return (frame[frame.day.isin(train)].reset_index(drop=True),
            frame[frame.day.eq(val)].reset_index(drop=True))


@dataclass
class RankingDataset:
    keys: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray | None
    group_sizes: np.ndarray
    feature_names: list[str]
    categorical_features: list[str]


def make_ranking_dataset(keys, X, y=None):
    validate_keys(keys)
    if not keys.index.equals(X.index) or not keys.index.is_unique:
        raise ValueError("Misaligned features")
    if y is not None and (len(y) != len(X) or
                          isinstance(y, pd.Series) and not keys.index.equals(y.index)):
        raise ValueError("Misaligned labels")
    if not pd.MultiIndex.from_frame(keys[KEYS]).is_monotonic_increasing:
        raise ValueError("Unsorted groups")
    sizes = keys.groupby("search_id", sort=False).size().to_numpy(dtype=np.int32)
    if sizes.sum() != len(X) or set(KEYS + ["target", "day"]) & set(X):
        raise ValueError("Invalid ranking data")
    labels = None if y is None else np.asarray(y, dtype=np.float32)
    if labels is not None and not np.isin(labels, [0, 1, 3]).all():
        raise ValueError("Invalid labels")
    return RankingDataset(keys[KEYS], X, labels, sizes, list(X),
                          list(X.select_dtypes("category")))
