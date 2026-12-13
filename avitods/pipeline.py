"""Stage orchestration. Only load_train can supply labelled data."""
from decimal import Decimal
import gc
import hashlib
from itertools import combinations
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

import numpy as np
import pandas as pd

from .config import (
    DATA, EXPECTED, EXPERIMENTS, KEYS, PACKER, SEED, STATES, TOLERANCE, Paths,
    digest, git_state, inputs, save_json, sha,
)
from .data import (
    SPLITS, RankingDataset, authorize, checked_report, load_test, load_train,
    make_ranking_dataset, make_split, reserve,
)
from .features import SCHEMA_VERSION, UNKNOWN, dataset, fit_feature_schema
from .metrics import breakdown, diagnostics, evaluate, slices
from .models import ADAPTERS, CONFIGS, EXTENSIONS, configuration
from .models.ensemble import blend_predictions, choose, ensembles, leader, similarity
from .submission import pack_and_verify, unpack, write_csv


def gpu_info():
    try:
        return subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader", "-i", "0",
        ], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    import catboost
    import lightgbm
    import numpy
    import pandas
    import xgboost

    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "gpu": gpu_info(),
        "libraries": {m.__name__: m.__version__
                      for m in (numpy, pandas, lightgbm, xgboost, catboost)},
    }


def probe_data(training):
    size = 1200 if training else 120
    keys = pd.DataFrame({"search_id": [f"{i // 12:04}" for i in range(size)],
                         "item_id": [f"{i % 12:02}" for i in range(size)]})
    rng = np.random.default_rng(42)
    y = np.tile([0, 0, 1, 3], size // 4)
    values = rng.normal(y, 0.5).astype(np.float32)
    values[::11] = np.nan
    cats = ["1", "2", None, "1" if training else UNKNOWN]
    X = pd.DataFrame({"value": values, "category": pd.Categorical(
        cats * (size // 4), categories=["1", "2", UNKNOWN])})
    return make_ranking_dataset(keys, X, y if training else None)


def probe(kind):
    config = configuration(kind, trees=5)
    adapter = ADAPTERS[config["library"]]
    train, test = probe_data(True), probe_data(False)
    model = adapter.train_model(train, config)
    before = adapter.predict(model, test, 5)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("model" + EXTENSIONS[config["library"]])
        adapter.save_model(model, path)
        after = adapter.predict(adapter.load_model(path), test, 5)
    if not np.isfinite(before).all() or np.ptp(before) == 0:
        raise ValueError(f"Invalid predictions: {kind}")
    np.testing.assert_array_equal(before, after)
    pack = runpy.run_path(str(PACKER))["pack_submission"]
    if pack(test.keys.assign(score=before)) != pack(test.keys.assign(score=after)):
        raise ValueError("Top-10 changed on load")
    return {"train": config["device"], "predict": "cpu", "reload": True}


def doctor():
    report = environment()
    report["available"] = {}
    report["excluded"] = {}
    for kind, (_, device, _) in CONFIGS.items():
        if device == "gpu" and not report["gpu"]:
            report["excluded"][kind] = "GPU unavailable"
            continue
        try:
            report["available"][kind] = probe(kind)
        except Exception as exc:
            if device == "cpu" or not unavailable(exc):
                raise
            report["excluded"][kind] = str(exc)
    return report


def unavailable(error):
    return any(token in str(error).lower() for token in (
        "out of memory", "bad allocation", "no cuda", "cuda driver", "cuda error 35",
        "not compiled with cuda", "no visible gpu", "insufficient memory", "no gpu devices"))


def manifest(stage, paths, run_id=None, solution_id=None):
    state = git_state()
    if paths.data == DATA and state["status"]:
        raise PermissionError("Commit changes before real experiments")
    return dict(stage=stage, run_id=run_id, solution_id=solution_id, git=state,
                inputs=inputs(paths, include_train=stage not in ("predict", "pack")),
                command=sys.orig_argv, seed=SEED, environment=environment(), split=SPLITS.get(stage))


def base_scores(frame, paths):
    _, values = evaluate(frame[KEYS], frame.target, frame.pctr)
    if paths.data == DATA and len(values) != EXPECTED[int(frame.day.iloc[0])]:
        raise ValueError("Incomplete evaluation cohort")
    return values


def baseline(paths=Paths()):
    report = manifest("baseline", paths)
    frame = load_train("baseline", None, paths)
    series = base_scores(frame, paths)
    report.update(E0=float(series.mean()), searches=len(series))
    save_json(paths.file("baseline"), report)
    return report


class MemoryMonitor:
    def __init__(self):
        self.stop = threading.Event()
        self.peak = None
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while True:
            try:
                usage = int(subprocess.check_output([
                    "nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ], timeout=10, text=True))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.peak = None
                return
            self.peak = max(self.peak or 0, usage)
            if self.stop.wait(0.15):
                return


def component_dataset(frame, schema, config, *, training=False):
    if "trained_trees" in config:
        from experiments.component import make_dataset
        return make_dataset(frame, schema, config, training=training)
    return dataset(frame, schema, training=training)


def component_predict(model, data, config):
    if "trained_trees" in config:
        from experiments.component import predict
        return predict(model, data, config)
    return ADAPTERS[config["library"]].predict(model, data, config["trees"])


def fit(train, config):
    monitor = MemoryMonitor() if config["device"] == "gpu" else None
    if monitor:
        monitor.thread.start()
    start = perf_counter()
    try:
        if "trained_trees" in config:
            from experiments.component import fit as research_fit
            model = research_fit(train, config)
        else:
            model = ADAPTERS[config["library"]].train_model(train, config)
        elapsed = perf_counter() - start
    finally:
        if monitor:
            monitor.stop.set()
            monitor.thread.join()
    if monitor and monitor.peak is None:
        raise RuntimeError("No VRAM measurements")
    return model, {"fit_seconds": elapsed, "peak_mib": monitor.peak if monitor else None}


def stress_data(day, schema):
    # Use only day-zero group sizes and vocabulary sizes, never the original labels.
    rng = np.random.default_rng(SEED)
    sizes = np.tile(day.groupby("search_id").size().to_numpy(dtype=np.int32), 5)
    n = int(sizes.sum())
    X = pd.DataFrame(index=range(n))
    for col in schema["names"]:
        if col in schema["categories"]:
            count = len(schema["categories"][col])
            X[col] = pd.Categorical.from_codes(rng.integers(-1, count, n),
                                                 [str(i) for i in range(count)] + [UNKNOWN])
        else:
            X[col] = rng.random(n, dtype=np.float32)
    starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
    searches = np.repeat([f"{i:08}" for i in range(len(sizes))], sizes)
    items = np.array([f"{i:06}" for i in range(sizes.max())])[np.arange(n) - starts]
    keys = pd.DataFrame({"search_id": searches, "item_id": items}, dtype="string")
    y = rng.choice(np.array([0, 1, 3], dtype=np.float32), n)
    return RankingDataset(keys, X, y, sizes, list(X), list(schema["categories"]))


def check_memory(day, schema, report):
    devices = [k for k in ("xgb", "cat_gpu") if k in report["available"]]
    if not devices:
        return
    synthetic = stress_data(day, schema)
    if report["official"] and len(synthetic.X) != 3_481_755:
        raise ValueError("Unexpected day-zero size")
    report["stress"] = {}
    for kind in devices:
        config = configuration(kind)
        for attempt in range(2):
            try:
                model, stats = fit(synthetic, config)
                del model
                report["stress"][kind] = dict(stats, rows=len(synthetic.X), config=config)
                break
            except Exception as exc:
                if not unavailable(exc):
                    raise
                if kind == "xgb" and not attempt:
                    config["quantile"] = True
                    report["quantile"] = True
                    continue
                report["excluded"][kind] = str(exc)
                del report["available"][kind]
                break
            finally:
                gc.collect()


def benchmark(paths=Paths()):
    report = manifest("benchmark", paths)
    checks = doctor()
    report.update(available=checks["available"], excluded=checks["excluded"],
                  official=paths.data == DATA, quantile=False, timings={})
    day = load_train("benchmark", None, paths)
    schema = fit_feature_schema(day.drop(columns="target"), {"blocks": "ABC"})
    report["schema"] = schema
    check_memory(day, schema, report)
    train = dataset(day, schema, training=True)
    variants = {kind: configuration(kind, trees=100) for kind in report["available"]}
    if "xgb" in variants:
        variants["xgb"]["quantile"] = report["quantile"]
    variants["xgb_cpu"] = configuration("xgb", trees=100)
    variants["xgb_cpu"].update(device="cpu", quantile=report["quantile"])
    variants["xgb_cpu"]["params"]["device"] = "cpu"
    classic = configuration("cat_gpu", trees=100)
    classic["device"] = "cpu"
    classic["params"] = dict(CONFIGS["cat_cpu"][2], loss_function="YetiRank")
    variants["classic_cpu"] = classic
    for name, config in variants.items():
        samples = []
        try:
            for _ in range(4):
                model, stats = fit(train, config)
                samples.append(stats)
                del model
        except Exception as exc:
            if config["device"] == "cpu" or not unavailable(exc):
                raise
            report["excluded"][name] = str(exc)
            del report["available"][name]
            continue
        median = np.median([s["fit_seconds"] for s in samples[1:]])
        report["timings"][name] = dict(median=float(median), samples=samples, config=config)
    save_json(paths.file("benchmark"), report)
    return report


def model_checksum(model, library):
    # Hash the native serialization without retaining unselected candidates.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("model" + EXTENSIONS[library])
        ADAPTERS[library].save_model(model, path)
        return sha(path)


def score_hash(scores):
    return hashlib.sha256(np.ascontiguousarray(scores).tobytes()).hexdigest()


def scored_row(spec, frame, prediction, base, masks, timing):
    if not prediction[KEYS].equals(frame[KEYS]):
        raise ValueError("Prediction keys changed")
    scores = prediction.score.to_numpy()
    _, values = evaluate(frame[KEYS], frame.target, scores)
    report = diagnostics(frame, scores, values, base, masks)
    report.update(spec=spec, timing=timing, prediction_sha256=score_hash(scores))
    return dict(spec=spec, report=report, values=values, prediction=prediction)


def single_states(name, kind, blocks, train, val, bench, base, masks, report):
    config = dict(configuration(kind, blocks, max(STATES)), id=name)
    if kind == "xgb":
        config["quantile"] = bench["quantile"]
    schema = fit_feature_schema(train.drop(columns="target"), config)
    report["schemas"][blocks] = schema
    model, timing = fit(dataset(train, schema, training=True), config)
    timing["model_sha256"] = model_checksum(model, config["library"])
    adapter = ADAPTERS[config["library"]]
    test = dataset(val, schema)
    rows = []
    for trees in STATES:
        spec = dict(id=name, components=[dict(config, trees=trees)], weights=[1])
        start = perf_counter()
        scores = adapter.predict(model, test, trees)
        times = dict(timing, predict_seconds=perf_counter() - start)
        rows.append(scored_row(spec, val, test.keys.assign(score=scores), base, masks, times))
    return rows


def history_effect(rows, masks):
    states = {(r["spec"]["id"], r["spec"]["components"][0]["trees"]): r for r in rows}
    history = {k: v for k, v in masks.items() if k.startswith("history")}
    result = {}
    for a, b in (("E2", "E3"), ("E5", "E6"), ("E10-AB", "E10"), ("E11-AB", "E11")):
        for trees in STATES:
            if (a, trees) in states and (b, trees) in states:
                result[f"{b}-{a}@{trees}"] = breakdown(
                    states[b, trees]["values"], states[a, trees]["values"], history)
    return result


def select(run_id, paths=Paths()):
    bench = authorize("select", run_id, paths)
    report = manifest("select", paths, run_id)
    reserve(paths.file("select", run_id), run_id)
    train, val = make_split(load_train("select", run_id, paths), "select")
    base = base_scores(val, paths)
    masks = slices(val, base.index)
    report.update(schemas={}, excluded=bench["excluded"].copy(), similarity={}, repeat=1)
    rows = []
    active = set(bench["available"])

    def add(name, kind, blocks):
        if kind not in active:
            return
        try:
            rows.extend(single_states(name, kind, blocks, train, val, bench, base, masks, report))
        except Exception as exc:
            if CONFIGS[kind][1] != "gpu" or not unavailable(exc):
                raise
            active.remove(kind)
            report["excluded"][kind] = str(exc)
            rows[:] = [r for r in rows if r["spec"]["components"][0]["kind"] != kind]

    for name, (kind, blocks) in EXPERIMENTS.items():
        add(name, kind, blocks)
    first = leader(rows)["spec"]["id"]
    if first in ("E10", "E11"):
        for blocks in ("A", "AB"):
            add(f"{first}-{blocks}", EXPERIMENTS[first][0], blocks)
    report["history"] = history_effect(rows, masks)
    for spec, parts in list(ensembles(rows)):
        for a, b in combinations(parts, 2):
            key = a["spec"]["id"] + "/" + b["spec"]["id"]
            if key not in report["similarity"]:
                report["similarity"][key] = similarity(a, b, base)
        start = perf_counter()
        blend = blend_predictions([p["prediction"] for p in parts], spec["weights"])
        rows.append(scored_row(spec, val, blend, base, masks, {"blend_seconds": perf_counter() - start}))
    winner = choose(rows)
    spec = dict(winner["spec"], inputs=report["inputs"], schema_version=SCHEMA_VERSION,
                split=SPLITS, seed=SEED)
    identity = digest(spec)
    report.update(solution=spec, solution_id=identity, official=winner["report"],
                  candidates=[row["report"] for row in rows], passed=True,
                  review_slices=winner["report"]["delta"] < 0)
    save_json(paths.file("select", run_id), report)
    return report


def verify_machine(report, solution):
    old, new = solution["environment"], report["environment"]
    for key in ("cpu", "python", "platform", "libraries"):
        if new[key] != old[key]:
            raise PermissionError(f"Changed environment: {key}")
    if any(c["device"] == "gpu" for c in solution["solution"]["components"]):
        if not new["gpu"] or new["gpu"].rsplit(",", 1)[0] != old["gpu"].rsplit(",", 1)[0]:
            raise PermissionError("Required GPU unavailable or changed")


def combine(parts, spec):
    return parts[0] if len(parts) == 1 else blend_predictions(parts, spec["weights"])


def evaluate_solution(spec, train, val, base, masks, repeat):
    predictions = []
    timings = {}
    schemas = {}
    for config in spec["components"]:
        name = config["id"]
        schema = fit_feature_schema(train.drop(columns="target"), config)
        schemas[name] = schema
        model, timings[name] = fit(component_dataset(train, schema, config, training=True), config)
        timings[name]["model_sha256"] = model_checksum(model, config["library"])
        test = component_dataset(val, schema, config)
        start = perf_counter()
        scores = component_predict(model, test, config)
        timings[name]["predict_seconds"] = perf_counter() - start
        predictions.append(test.keys.assign(score=scores))
        del model, test
    row = scored_row(spec, val, combine(predictions, spec), base, masks, timings)
    return dict(row["report"], repeat=repeat, schemas=schemas)


def finish_evaluation(stage, results, reference):
    scores = [Decimal(str(r["ndcg"])) for r in results]
    gap = abs(scores[0] - Decimal(str(reference))) if stage == "reproduce" else max(scores) - min(scores)
    passed = gap <= Decimal(str(TOLERANCE))
    return dict(official=results[0], repeats=results, difference=float(gap),
                passed=passed, reason=None if passed else "NDCG tolerance exceeded")


def validate(stage, run_id, paths=Paths()):
    if stage not in ("confirm", "holdout", "reproduce"):
        raise ValueError("Invalid evaluation stage")
    solution = authorize(stage, run_id, paths)
    path = paths.file(stage, run_id)
    if path.exists():
        return checked_report(paths, stage, solution)
    report = manifest(stage, paths, run_id, solution["solution_id"])
    verify_machine(report, solution)
    spec = solution["solution"]
    reference = (checked_report(paths, "holdout", solution)["official"]["ndcg"]
                 if stage == "reproduce" else None)
    train, val = make_split(load_train(stage, run_id, paths), stage)
    base = base_scores(val, paths)
    masks = slices(val, base.index)
    gpu = any(c["device"] == "gpu" for c in spec["components"])
    count = 3 if stage == "confirm" and gpu else 1
    results = [evaluate_solution(spec, train, val, base, masks, i + 1) for i in range(count)]
    report.update(finish_evaluation(stage, results, reference))
    delta = report["official"]["delta"]
    original = solution["official"]["delta"]
    report["review_slices"] = bool(min(original, delta) < 0 or np.sign(delta) != np.sign(original))
    save_json(path, report)
    return report


def train(run_id, paths=Paths()):
    solution = authorize("train", run_id, paths)
    path = paths.file("train", run_id)
    if path.exists():
        return checked_report(paths, "train", solution)
    report = manifest("train", paths, run_id, solution["solution_id"])
    verify_machine(report, solution)
    reserve(path, solution["solution_id"])
    frame = load_train("train", run_id, paths)
    report.update(models=[], repeat=1, passed=True)
    for config in solution["solution"]["components"]:
        schema = fit_feature_schema(frame.drop(columns="target"), config)
        model, stats = fit(component_dataset(frame, schema, config, training=True), config)
        library = config["library"]
        model_path = path.parent / (config["id"] + EXTENSIONS[library])
        ADAPTERS[library].save_model(model, model_path)
        report["models"].append(dict(config=config, timing=stats, schema=schema,
                                     file=model_path.name, sha256=sha(model_path)))
        del model
    report["artifacts_id"] = digest(report["models"])
    save_json(path, report)
    return report


def predict(run_id, paths=Paths()):
    solution = authorize("predict", run_id, paths)
    spec = solution["solution"]
    trained = checked_report(paths, "train", solution)
    if digest(trained["models"]) != trained["artifacts_id"]:
        raise PermissionError("Changed model manifest")
    path = paths.file("predict", run_id)
    report = manifest("predict", paths, run_id, solution["solution_id"])
    test = load_test(paths)
    parts = []
    start = perf_counter()
    for config, artifact in zip(spec["components"], trained["models"], strict=True):
        model_path = path.parent / artifact["file"]
        if artifact["config"] != config or sha(model_path) != artifact["sha256"]:
            raise PermissionError("Changed model or configuration")
        adapter = ADAPTERS[config["library"]]
        model = adapter.load_model(model_path)
        data = component_dataset(test, artifact["schema"], config)
        scores = component_predict(model, data, config)
        parts.append(data.keys.assign(score=scores))
        del model, data
    result = combine(parts, spec)
    destination = path.parent / "submission.csv"
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        candidate = Path(folder) / destination.name
        write_csv(candidate, result, paths)
        checksum = sha(candidate)
        if path.exists() and checked_report(paths, "predict", solution)["sha256"] != checksum:
            raise ValueError("Predictions changed since first run")
        if destination.exists() and sha(destination) != checksum:
            raise ValueError("Existing CSV differs")
        if not destination.exists():
            candidate.replace(destination)
    report.update(sha256=checksum, rows=len(result), passed=True, predict_seconds=perf_counter() - start)
    save_json(path, report)
    return report


def pack(run_id, paths=Paths()):
    solution = authorize("pack", run_id, paths)
    path = paths.file("pack", run_id)
    csv = path.parent / "submission.csv"
    if sha(csv) != checked_report(paths, "predict", solution)["sha256"]:
        raise PermissionError("Submission changed")
    report = manifest("pack", paths, run_id, solution["solution_id"])
    destination = path.parent / "submission-top10.txt"
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder)
        if paths.data == DATA or (paths.data / "packed_sample_submission.csv").exists():
            sample = temp / "sample"
            sample.mkdir()
            (sample / csv.name).hardlink_to(paths.data / "sample_submission.csv")
            pack_and_verify(sample / csv.name, paths, reference=True)
        (temp / csv.name).hardlink_to(csv)
        verified = pack_and_verify(temp / csv.name, paths)
        candidate = temp / destination.name
        if path.exists() and checked_report(paths, "pack", solution)["packed"] != verified:
            raise ValueError("Packed predictions changed")
        if destination.exists() and unpack(destination) != unpack(candidate):
            raise ValueError("Existing top-10 differs")
        if not destination.exists():
            candidate.replace(destination)
    report.update(packed=verified, passed=True)
    save_json(path, report)
    return report
