"""Run one registered candidate against the reproduced E11 day-2 scores."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

from avitods.config import DATA, git_state, save_json, sha
from avitods.data import frozen, load_train, make_split
from avitods.features import dataset, fit_feature_schema
from avitods.metrics import diagnostics, evaluate, slices
from avitods.pipeline import base_scores, manifest, model_checksum, score_hash, verify_machine
from . import history, memory, preconfirm


def candidate(parent, changes):
    """The proposal is declarative. No arbitrary commands, data paths or stages."""
    config = dict(parent, params=parent["params"].copy())
    if not isinstance(changes, dict):
        raise ValueError("Expected a changes object")
    for key, value in changes.items():
        if key == "features":
            allowed = preconfirm.TEXT + preconfirm.PRICE
            if (not isinstance(value, list) or any(v not in allowed for v in value)
                    or len(value) != len(set(value))):
                raise ValueError("Unknown or duplicate feature")
            config[key] = [v for v in allowed if v in value]
        elif key == "offset" and type(value) is bool:
            config[key] = value
        elif key == "trees" and type(value) is int and 1 <= value <= 300:
            config[key] = value
        elif key == "depth" and type(value) is int and 1 <= value <= 10:
            config["params"][key] = value
        elif (key in ("learning_rate", "l2_leaf_reg") and type(value) in (int, float)
              and 0 < value <= (1 if key == "learning_rate" else 100)):
            config["params"][key] = int(value) if value == int(value) else float(value)
        else:
            raise ValueError(f"Unsupported change or value: {key}")
    if config == parent:
        raise ValueError("No change. To repeat an idea, use a new run ID")
    config["trained_trees"] = config["trees"]
    return config


def propose(db, paths, proposal):
    required = {"id", "parent", "author", "hypothesis", "changes"}
    optional = {"sources", "references"}
    if not isinstance(proposal, dict) or not required <= proposal.keys() <= required | optional:
        raise ValueError("Expected id, parent, author, hypothesis, changes and optional sources/references")
    if not isinstance(proposal["parent"], str):
        raise ValueError("Expected parent ID")
    name = proposal["id"]
    paths.file("comparison", name)  # Apply the project's ID policy.
    parent = memory.get_idea(db, proposal["parent"])
    config = candidate(parent["config"], proposal["changes"])
    sources = proposal.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(v, str) for v in sources):
        raise ValueError("Expected a list of sources")
    papers = proposal.get("references", [])
    memory.validate_references(papers)
    with db:
        memory.insert_idea(db, name, parent["id"], sources, proposal["hypothesis"],
                           proposal["author"], config)
        if papers:
            db.execute("INSERT INTO literature VALUES(?,?)", (name, memory.encode(papers)))
    return memory.get_idea(db, name)


def features(frame, schema, config, training=False):
    data = dataset(frame, schema, training=training)
    if config["features"]:
        raw = frame.loc[data.X.index].drop(columns="target", errors="ignore")
        extra = preconfirm.extra_features(raw)[config["features"]]
        x = pd.concat([data.X, extra], axis=1)
        data = replace(data, X=x, feature_names=list(x))
    return data


def measure(paths, run_id, config, original, control, folder):
    train, val = make_split(load_train("select", run_id, paths), "select")
    base = base_scores(val, paths)
    if (not base.index.equals(control.index)
            or not np.allclose(base, control.pctr, atol=1e-12, rtol=0)):
        raise ValueError("Different day-2 evaluation cohort or pctr")
    schema = fit_feature_schema(train.drop(columns="target"), config)
    if schema != original["schemas"]["ABC"]:
        raise ValueError("Changed training schema")
    learn = features(train, schema, config, training=True)
    test = features(val.drop(columns="target"), schema, config)
    variant = "H4" if config["offset"] else history.CONTROL
    print("Fitting", run_id, config["trained_trees"], "trees", flush=True)
    start = perf_counter()
    model = preconfirm.train_model(learn, dict(config, trees=config["trained_trees"]), variant)
    trained = perf_counter()
    scores = preconfirm.predict(model, test, config["trees"], variant)
    predicted = perf_counter()
    _, values = evaluate(test.keys, val.target, scores)
    row = diagnostics(val, scores, values, base, slices(val, base.index))
    paired = preconfirm.paired(values, control[history.CONTROL])
    # The historical four-way correction belongs only to preconfirm-001.
    del paired["adjusted"]
    csv = folder / "per_search.csv"
    values.to_csv(csv, index_label="search_id", header=["candidate"], mode="x")
    row.update(paired=paired, features=learn.feature_names, fit_seconds=trained - start,
               predict_seconds=predicted - trained, model_sha256=model_checksum(model, "catboost"),
               prediction_sha256=score_hash(scores), per_search_sha256=sha(csv))
    return row


def check_open(paths):
    for stage in ("confirm", "holdout"):
        path = paths.file(stage, preconfirm.PARENT)
        if path.exists() or path.with_suffix(".reserved").exists():
            raise PermissionError("Day-2 exploration is closed")


def execute(db, paths, record, folder):
    run_id = record["run_id"]
    original = frozen(paths, preconfirm.PARENT)
    previous, control = history.evidence(paths)
    indexed = db.execute("SELECT manifest FROM runs WHERE id=?",
                         (f"{history.STUDY}-{history.CONTROL}",)).fetchone()
    checksum = sha(paths.file("comparison", history.STUDY))
    if not indexed or json.loads(indexed[0])["report_sha256"] != checksum:
        raise ValueError("Control does not match the indexed report")
    data = manifest("select", paths, run_id)
    verify_machine(data, original)
    if data["git"] != record["git"]:
        raise RuntimeError("Code changed before execution")
    record.update(data)
    record.update(stage="research", access_stage="select", control_sha256=checksum,
                  parent_id=previous["parent_id"], parent_sha256=previous["parent_sha256"])
    save_json(folder / "report.json", record)
    check_open(paths)
    row = measure(paths, run_id, record["idea"]["config"], original, control, folder)
    check_open(paths)
    if (git_state() != record["git"]
            or sha(paths.file("select", preconfirm.PARENT)) != previous["parent_sha256"]
            or sha(paths.file("comparison", history.STUDY)) != checksum):
        raise RuntimeError("Code or control changed during execution")
    metrics = history.compact(row, "ci95")
    if not math.isfinite(metrics["ndcg"]):
        raise ValueError("Non-finite NDCG")
    result = history.verdict(metrics, previous["results"][history.CONTROL]["contact_recall"])
    save_json(folder / "report.json", dict(record, complete=True, verdict=result, result=row))
    print(result, memory.encode(metrics), flush=True)
    return metrics, result


def run(db, paths, name, run_id):
    idea = memory.get_idea(db, name)
    paths.file("comparison", run_id)
    check_open(paths)
    state = git_state()
    if paths.data == DATA and state["status"]:
        raise PermissionError("Commit changes before real experiments")
    folder = paths.outputs / "research" / "runs" / run_id
    artifacts = {key: str(folder / filename) for key, filename in (
        ("log", "run.log"), ("report", "report.json"), ("per_search", "per_search.csv"))}
    record = dict(run_id=run_id, idea=idea, git=state, artifacts=artifacts,
                  control=history.CONTROL, study=history.STUDY, complete=False)
    if folder.exists():
        raise FileExistsError(folder)
    memory.start(db, run_id, idea["id"], record)
    try:
        folder.mkdir(parents=True, exist_ok=False)
        with (Path(artifacts["log"]).open("x", encoding="utf-8") as log,
              redirect_stdout(log), redirect_stderr(log)):
            try:
                print(memory.encode(record), flush=True)
                metrics, result = execute(db, paths, record, folder)
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        memory.finish(db, run_id, status, manifest=record, error=f"{type(exc).__name__}: {exc}")
        raise
    record.update(complete=True, verdict=result)
    memory.finish(db, run_id, "completed", manifest=record, metrics=metrics, verdict=result)
    return dict(run=run_id, verdict=result, metrics=metrics, artifacts=artifacts)
