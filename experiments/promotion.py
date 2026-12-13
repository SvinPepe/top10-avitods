"""Replay a completed research run through the standard evaluator, then freeze it."""
from pathlib import Path

import numpy as np

from avitods import pipeline
from avitods.config import SEED, component_code, digest, git_state, inputs, read_json, save_json, sha
from avitods.data import SPLITS, authorize, frozen, load_train, make_split, reserve
from avitods.features import SCHEMA_VERSION
from avitods.metrics import slices
from . import history, preconfirm, runner


def fingerprint(paths):
    return dict(inputs(paths), research_component=component_code(),
                replay_code=sha(Path(__file__)))


def source(db, paths, run_id):
    paths.file("select", run_id)  # Validate the ID before constructing paths.
    row = db.execute("SELECT idea, status FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None or row["status"] != "completed":
        raise ValueError("Expected a completed research run")
    old, cohort = history.evidence(paths)
    checksum = sha(paths.file("comparison", history.STUDY))
    latest, values = runner.parent_scores(db, paths, row["idea"], cohort, checksum)
    if latest != run_id:
        raise ValueError("Use the latest completed measurement of the idea")
    path = paths.outputs / "research" / "runs" / run_id / "report.json"
    report = read_json(path)
    if (report["stage"] != "research" or report["access_stage"] != "select"
            or report["split"] != [[0], 2] or report["seed"] != SEED or report["git"]["status"]
            or report["parent_sha256"] != old["parent_sha256"]
            or abs(values.mean() - report["result"]["ndcg"]) > 1e-12):
        raise ValueError("Source does not match the day-2 protocol")
    return report, sha(path), cohort


def replay(db, paths, source_id, run_id):
    runner.check_open(paths)
    reference, checksum, cohort = source(db, paths, source_id)
    config = reference["idea"]["config"]
    current = fingerprint(paths)
    if any(current[key] != value for key, value in reference["inputs"].items()
           if key != "code"):
        raise ValueError("Source inputs changed")
    state = git_state()
    host = dict(environment=pipeline.environment())
    pipeline.verify_machine(host, frozen(paths, preconfirm.PARENT))
    authorize("select", run_id, paths)
    path = paths.file("research-replay", run_id)
    if path.exists():
        raise FileExistsError(path)
    reserve(path, checksum)
    train, val = make_split(load_train("select", run_id, paths), "select")
    base = pipeline.base_scores(val, paths)
    if not base.index.equals(cohort.index) or not np.allclose(base, cohort.pctr, atol=1e-12, rtol=0):
        raise ValueError("Changed day-2 cohort or pctr")
    spec = dict(id=reference["idea"]["id"], components=[config], weights=[1])
    official = pipeline.evaluate_solution(spec, train, val, base, slices(val, base.index), 1)
    for field in ("prediction_sha256", "ndcg", "contact_recall", "searches"):
        if official[field] != reference["result"][field]:
            raise ValueError(f"Day-2 replay mismatch: {field}")
    runner.check_open(paths)
    _, final_checksum, _ = source(db, paths, source_id)
    if final_checksum != checksum or current != fingerprint(paths) or state != git_state():
        raise RuntimeError("Replay inputs or code changed during evaluation")
    result = dict(host, stage="research-replay", run_id=run_id, source=source_id,
                  source_sha256=checksum, git=state, inputs=current, official=official,
                  spec=spec, passed=True)
    save_json(path, result)
    return result


def freeze(db, paths, run_id):
    runner.check_open(paths)
    replayed = read_json(paths.file("research-replay", run_id))
    manifest = pipeline.manifest("select", paths, run_id)
    reference, checksum, _ = source(db, paths, replayed["source"])
    config = reference["idea"]["config"]
    spec = dict(id=reference["idea"]["id"], components=[config], weights=[1])
    pipeline.verify_machine(manifest, dict(environment=replayed["environment"], solution=spec))
    if (replayed["stage"] != "research-replay" or replayed["run_id"] != run_id
            or replayed["passed"] is not True or replayed["source_sha256"] != checksum
            or replayed["inputs"] != fingerprint(paths) or replayed["spec"] != spec
            or any(replayed["official"][k] != reference["result"][k]
                   for k in ("prediction_sha256", "ndcg", "contact_recall", "searches"))):
        raise ValueError("Replay evidence differs from the current candidate")
    spec.update(inputs=dict(manifest["inputs"], research_component=component_code()),
                schema_version=SCHEMA_VERSION, split=SPLITS, seed=SEED)
    target = paths.file("select", run_id)
    authorize("select", run_id, paths)
    reserve(target, digest(spec))
    manifest.update(solution=spec, solution_id=digest(spec), passed=True,
                    official=replayed["official"], research_source=dict(id=replayed["source"], sha256=checksum))
    save_json(target, manifest)
    return manifest
