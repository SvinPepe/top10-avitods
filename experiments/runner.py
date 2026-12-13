"""Run one registered candidate against the reproduced E11 day-2 scores."""
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

from avitods.config import DATA, KEYS, git_state, read_json, save_json, sha
from avitods.data import authorize, frozen, load_train, make_ranking_dataset, make_split
from avitods.features import build_features, dataset, fit_feature_schema
from avitods.metrics import breakdown, diagnostics, evaluate, slices
from avitods.pipeline import base_scores, manifest, model_checksum, score_hash, verify_machine
from . import component, esci, history, lexical, lgb_offset, memory, preconfirm

ALLOWED_COMPARISONS = (lgb_offset.SOLO, lgb_offset.BLEND, *esci.MODES)


def candidate(parent, changes):
    """The proposal is declarative. No arbitrary commands, data paths or stages."""
    config = dict(parent, params=parent["params"].copy())
    if not isinstance(changes, dict):
        raise ValueError("Expected a changes object")
    if "comparison" in parent:
        raise ValueError("Use the original CatBoost parent for comparisons")
    if "comparison" in changes:
        if (len(changes) != 1 or not parent["offset"] or
                changes["comparison"] not in ALLOWED_COMPARISONS):
            raise ValueError("Expected an isolated offset comparison")
        return dict(config, comparison=changes["comparison"])
    for key, value in changes.items():
        if key == "features":
            config[key] = lexical.normalize(value)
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
    # Reverting H4 (or removing H1/H2) must identify the existing E11, including
    # its historical training length, rather than register another 200-tree prefix.
    control = memory.get_idea(db, history.CONTROL)["config"]
    if dict(config, trained_trees=control["trained_trees"]) == control:
        config = control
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


def prepare(paths, run_id, config, original, control):
    train, val = make_split(load_train("select", run_id, paths), "select")
    base = base_scores(val, paths)
    if (not base.index.equals(control.index)
            or not np.allclose(base, control.pctr, atol=1e-12, rtol=0)):
        raise ValueError("Different day-2 evaluation cohort or pctr")
    schema = fit_feature_schema(train.drop(columns="target"), config)
    if schema != original["schemas"]["ABC"]:
        raise ValueError("Changed training schema")
    learn = dataset(train, schema, training=True)
    test = dataset(val.drop(columns="target"), schema)
    masks = slices(val, base.index)
    digits = val["query"].str.contains(r"\d", na=False).groupby(val.search_id).any().loc[base.index]
    masks.update(digits=digits, no_digits=~digits)
    return dict(learn=learn, test=test, base=base, masks=masks, val=val,
                corpus=train[["item_id", "title"]],
                raw_train=train.loc[learn.X.index].drop(columns="target"),
                all_train=train, schema=schema)


def _ensure_extras(parts, columns):
    if component.needs_extra(columns) and "extra" not in parts:
        parts["extra"] = (preconfirm.extra_features(parts["raw_train"]),
                          preconfirm.extra_features(parts["val"].drop(columns="target")))
    names = [c for c in columns if c in lexical.NAMES]
    if ("idf__coverage" in names or lexical.NEIGHBOR in names) and "idf" not in parts:
        parts["idf"] = lexical.fit_idf(parts["corpus"])
    return names


def _extend_with_features(data, raw, columns, extra, idf):
    base = [c for c in columns if c not in lexical.NAMES]
    data = component.extend(data, extra, base)
    names = [c for c in columns if c in lexical.NAMES]
    if not names:
        return data
    fields = ["query", "title"]
    if lexical.NEIGHBOR in names:
        fields.append("pctr")
    return lexical.extend(data, raw[fields], names, idf)


def matrices(parts, columns):
    train, test = parts["learn"], parts["test"]
    if not columns:
        return train, test
    _ensure_extras(parts, columns)
    a, b = parts.get("extra", (None, None))
    idf = parts.get("idf")
    return (_extend_with_features(train, parts["raw_train"], columns, a, idf),
            _extend_with_features(test, parts["val"], columns, b, idf))


def all_matrices(parts, columns):
    if "all_learn" not in parts:
        full = parts["all_train"]
        raw_all = full.drop(columns="target")
        parts["all_learn"] = make_ranking_dataset(
            full[KEYS], build_features(raw_all, parts["schema"]), full.target
        )
        parts["raw_all"] = raw_all
    all_learn, raw_all = parts["all_learn"], parts["raw_all"]
    if not columns:
        return all_learn
    _ensure_extras(parts, columns)
    if component.needs_extra(columns) and "extra_all" not in parts:
        parts["extra_all"] = preconfirm.extra_features(raw_all)
    return _extend_with_features(
        all_learn, raw_all, columns, parts.get("extra_all"), parts.get("idf")
    )


def parent_scores(db, paths, parent, control, checksum):
    if parent in history.IDEAS:
        return f"{history.STUDY}-{parent}", control[parent]
    row = db.execute("""SELECT id,manifest,metrics FROM runs WHERE idea=? AND status='completed'
                        ORDER BY rowid DESC LIMIT 1""", (parent,)).fetchone()
    if row is None:
        return None  # Manual proposals may have an unmeasured parent.
    folder = paths.outputs / "research" / "runs" / row["id"]
    record = json.loads(row["manifest"])
    report = read_json(folder / "report.json")
    csv = folder / "per_search.csv"
    if (record["control_sha256"] != checksum or not report["complete"]
            or report["run_id"] != row["id"] or report["idea"]["id"] != parent
            or record.get("per_search_sha256", report["result"]["per_search_sha256"]) != sha(csv)):
        raise ValueError("Changed parent scores")
    values = pd.read_csv(csv, index_col="search_id", dtype={"search_id": "string"},
                         keep_default_na=False, converters={"candidate": float})
    if (list(values) != ["candidate"] or not values.index.equals(control.index)
            or not values.candidate.between(0, 1 + 1e-12).all()
            or abs(values.candidate.mean() - json.loads(row["metrics"])["ndcg"]) > 1e-12):
        raise ValueError("Invalid parent cohort or NDCG")
    return row["id"], values.candidate


def _run_comparison(mode, run_id, config, parts, learn, test, expected_hash, all_learn=None):
    original = dict(config)
    original.pop("comparison")
    trees = config["trained_trees"]
    start = perf_counter()
    if mode == lgb_offset.SOLO:
        trees = lgb_offset.TREES
        model = lgb_offset.fit(learn)
        trained = perf_counter()
        scores = lgb_offset.predict(model, test)
        parts["lgb_cache"] = dict(parent=original, scores=scores, hash=score_hash(scores), run=run_id)
        meta = dict(lgb_params=lgb_offset.lightgbm.PARAMS, lgb_trees=trees,
                    fitted_library="lightgbm", fitted_trees=trees, cat_prediction_sha256=expected_hash)
        return model, scores, meta, [], start, trained
    if mode == esci.ESCI_SOLO:
        model, q = esci.fit_multiclass(all_learn, config)
        trained = perf_counter()
        scores = esci.predict_expected(model, test, trees, q)
        parts["esci_cache"] = dict(parent=original, scores=scores, hash=score_hash(scores),
                                   run=run_id, contact_share=q,
                                   train_rows=len(all_learn.X), train_searches=len(all_learn.group_sizes))
        meta = dict(fitted_library="catboost", loss_function="MultiClass", include_zero_groups=True,
                    train_rows=len(all_learn.X), train_searches=len(all_learn.group_sizes),
                    contact_share=q, fitted_trees=trees, cat_prediction_sha256=expected_hash)
        return model, scores, meta, [], start, trained
    if mode in esci.EXTRA_SEEDS:
        seed = esci.EXTRA_SEEDS[mode]
        model = esci.fit_seed(learn, config, seed)
        trained = perf_counter()
        scores = component.predict(model, test, config)
        parts.setdefault("seed_cache", {})[seed] = dict(
            parent=original, scores=scores, hash=score_hash(scores), run=run_id
        )
        meta = dict(fitted_library="catboost", fitted_trees=trees, random_seed=seed,
                    cat_prediction_sha256=expected_hash)
        return model, scores, meta, [], start, trained
    model = component.fit(learn, config)
    trained = perf_counter()
    cat_scores = component.predict(model, test, config)
    if mode == lgb_offset.BLEND:
        cached = parts.get("lgb_cache")
        scores, equal = lgb_offset.evaluate_blend(test, cat_scores, expected_hash, cached, original)
        meta = dict(lgb_params=lgb_offset.lightgbm.PARAMS, lgb_trees=lgb_offset.TREES,
                    fitted_library="catboost", fitted_trees=trees, cat_prediction_sha256=expected_hash,
                    lgb_run=cached["run"], lgb_prediction_sha256=cached["hash"],
                    cat_lgb_weights=lgb_offset.WEIGHTS)
        return model, scores, meta, [("equal_rank", "equal_rank.csv", "equal_sha256", equal)], start, trained
    if mode == esci.ESCI_BLEND:
        cached = parts.get("esci_cache")
        scores, equal = esci.evaluate_esci_blend(test, cat_scores, expected_hash, cached, original)
        meta = dict(fitted_library="catboost", fitted_trees=trees, cat_prediction_sha256=expected_hash,
                    esci_run=cached["run"], esci_prediction_sha256=cached["hash"],
                    contact_share=cached["contact_share"], cat_esci_weights=esci.WEIGHTS)
        return model, scores, meta, [("equal_rank", "equal_rank.csv", "equal_sha256", equal)], start, trained
    if mode == esci.SEED_BLEND:
        cache = parts.get("seed_cache") or {}
        scores, two_seed, rank_three = esci.evaluate_seed_blend(
            test, cat_scores, expected_hash, cache, original
        )
        meta = dict(fitted_library="catboost", fitted_trees=trees, cat_prediction_sha256=expected_hash,
                    seeds=list(esci.SEEDS),
                    seed_runs={str(s): cache[s]["run"] for s in (43, 44)},
                    seed_hashes={str(s): cache[s]["hash"] for s in (43, 44)})
        alts = [("two_seed_score", "two_seed_score.csv", "two_seed_score_sha256", two_seed),
                ("rank_blend", "rank_blend.csv", "rank_blend_sha256", rank_three)]
        return model, scores, meta, alts, start, trained
    raise ValueError(f"Unsupported comparison mode: {mode}")


def measure(run_id, config, parts, control, folder, parent, expected_hash=None):
    val, base, masks = parts["val"], parts["base"], parts["masks"]
    learn, test = matrices(parts, config["features"])
    mode = config.get("comparison")
    all_learn = None
    if mode == esci.ESCI_SOLO:
        all_learn = all_matrices(parts, config["features"])
        if all_learn.feature_names != test.feature_names:
            raise ValueError("Mismatched all-search feature schema")
    library = "lightgbm" if mode == lgb_offset.SOLO else "catboost"
    trees = lgb_offset.TREES if mode == lgb_offset.SOLO else config["trained_trees"]
    print("Fitting", run_id, library, trees, "trees", flush=True)
    if mode:
        model, scores, comparison, alts, start, trained = _run_comparison(
            mode, run_id, config, parts, learn, test, expected_hash, all_learn
        )
    else:
        start = perf_counter()
        model = component.fit(learn, config)
        trained = perf_counter()
        scores = component.predict(model, test, config)
        comparison, alts = {}, []
    predicted = perf_counter()
    _, values = evaluate(test.keys, val.target, scores)
    row = diagnostics(val, scores, values, base, masks)
    if mode:
        row["comparison"] = comparison
    for key, filename, sha_key, alt_scores in alts:
        _, alt = evaluate(test.keys, val.target, alt_scores)
        diagnostic = diagnostics(val, alt_scores, alt, base, masks)
        diagnostic.update(vs_parent=history.contrast(alt, parent[1]),
                          slices_vs_parent=breakdown(alt, parent[1], masks),
                          prediction_sha256=score_hash(alt_scores))
        comparison[key] = diagnostic
        alt.to_csv(folder / filename, index_label="search_id", header=["candidate"], mode="x")
        comparison[sha_key] = sha(folder / filename)
    row["vs_control"] = breakdown(values, control[history.CONTROL], masks)
    if parent:
        run, reference = parent
        row["vs_parent"] = dict(run=run, **history.contrast(values, reference),
                                slices=breakdown(values, reference, masks))
    paired = preconfirm.paired(values, control[history.CONTROL])
    # The historical four-way correction belongs only to preconfirm-001.
    del paired["adjusted"]
    csv = folder / "per_search.csv"
    values.to_csv(csv, index_label="search_id", header=["candidate"], mode="x")
    row.update(paired=paired, features=learn.feature_names, fit_seconds=trained - start,
               predict_seconds=predicted - trained, model_sha256=model_checksum(model, library),
               prediction_sha256=score_hash(scores), per_search_sha256=sha(csv))
    return row


def check_open(paths):
    for pattern in ("*/confirm.json", "*/confirm.reserved"):
        if any((paths.outputs / "experiments").glob(pattern)):
            raise PermissionError("Day-2 exploration is closed")
    for stage in ("confirm", "holdout"):
        path = paths.file(stage, preconfirm.PARENT)
        if path.exists() or path.with_suffix(".reserved").exists():
            raise PermissionError("Day-2 exploration is closed")


def execute(db, paths, record, folder, cache):
    run_id = record["run_id"]
    original = frozen(paths, preconfirm.PARENT)
    previous, control = history.evidence(paths, cache)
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
    idea = record["idea"]
    parent = parent_scores(db, paths, idea["parent"], control, checksum)
    # A cache lives only inside one locked cycle. Re-authorize every run ID,
    # including hits, and fail closed on any mismatch with the original snapshot.
    key = (paths, data["inputs"], data["git"], data["split"], cache["evidence_key"])
    if "parts" in cache:
        authorize("select", run_id, paths)
        if cache["key"] != key:
            raise RuntimeError("Research inputs changed during cycle")
        record["reused_from"] = cache["prepared_by"]
    else:
        parts = prepare(paths, run_id, idea["config"], original, control)
        cache.update(key=key, parts=parts, prepared_by=run_id)
    check_open(paths)
    expected_hash = None
    if "comparison" in idea["config"]:
        if not parent or idea["parent"] in history.IDEAS:
            raise ValueError("Expected a measured research parent")
        source = read_json(folder.parent / parent[0] / "report.json")
        if dict(source["idea"]["config"], comparison=idea["config"]["comparison"]) != idea["config"]:
            raise ValueError("Comparison configuration differs from the measured parent")
        expected_hash = source["result"]["prediction_sha256"]
        if idea["config"]["comparison"] == lgb_offset.BLEND and "lgb_cache" not in cache["parts"]:
            raise ValueError("Run LightGBM first in the same cycle")
        esci.validate_cache(idea["config"]["comparison"], cache["parts"], source["idea"]["config"])
    row = measure(run_id, idea["config"], cache["parts"], control, folder, parent, expected_hash)
    check_open(paths)
    if (git_state() != record["git"]
            or sha(paths.file("select", preconfirm.PARENT)) != previous["parent_sha256"]
            or sha(paths.file("comparison", history.STUDY)) != checksum
            or sha(paths.file("comparison", history.STUDY).with_name("per_search.csv"))
            != previous["per_search_sha256"]):
        raise RuntimeError("Code or control changed during execution")
    metrics = history.compact(row, "ci95")
    record["per_search_sha256"] = row["per_search_sha256"]
    metrics["slices_vs_E11"] = history.signals(row)
    if parent and idea["parent"] != history.CONTROL:
        metrics["contrasts"] = {idea["parent"]: {k: row["vs_parent"][k] for k in ("delta", "se")}}
    if not math.isfinite(metrics["ndcg"]):
        raise ValueError("Non-finite NDCG")
    result = history.verdict(metrics, previous["results"][history.CONTROL]["contact_recall"])
    save_json(folder / "report.json", dict(record, complete=True, verdict=result, result=row))
    print(result, memory.encode(metrics), flush=True)
    return metrics, result


def run(db, paths, name, run_id, *, cache=None):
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
                metrics, result = execute(db, paths, record, folder, {} if cache is None else cache)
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
