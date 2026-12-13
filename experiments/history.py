"""Verify the existing day-2 comparison and index it without retraining."""
from pathlib import Path

import numpy as np
import pandas as pd

from avitods.config import DATA, EXPECTED, SEED, digest, read_json, sha
from . import memory, preconfirm

STUDY = "preconfirm-001"
CONTROL = preconfirm.CONTROL
PROTOCOL = Path(preconfirm.__file__).with_name("HYPOTHESES.md")
IDEAS = {
    CONTROL: (None, [], "Контроль m53-001, CatBoost CPU, A+B+C"),
    "H1": (CONTROL, [], "Частичные совпадения текста и чисел помогут различать модели товара"),
    "H2": (CONTROL, [], "Сравнение цен внутри выдачи и давность просмотра уточнят предпочтения"),
    "H3": ("H1", ["H2"], "Текстовые и ценовые признаки дополняют друг друга"),
    "H4": (CONTROL, [], "Поправка к logit(pctr) сохранит сигнал открытия карточки"),
}


def compact(row, interval):
    paired = row["paired"]
    return dict(ndcg=row["ndcg"], searches=row["searches"], pctr=row["E0"],
                delta_pctr=row["delta"], contact_recall=row["contact_recall"],
                delta=paired["delta"], se=paired["se"], interval=paired[interval],
                confidence=0.9875 if interval == "adjusted" else 0.95)


def verdict(metrics, recall):
    low, high = metrics["interval"]
    if high < 0:
        return "worse"
    if metrics["contact_recall"] < recall:
        return "recall_drop"
    return "promising" if low > 0 else "inconclusive"


def evidence(paths, cache=None):
    path = paths.file("comparison", STUDY)
    csv = path.with_name("per_search.csv")
    frozen = paths.file("select", preconfirm.PARENT)
    # Hash even on a hit. Never reuse the bootstrap verification after a file change.
    fingerprint = dict(report_sha256=sha(path), per_search_sha256=sha(csv), parent_sha256=sha(frozen),
                       script_sha256=sha(Path(preconfirm.__file__)), protocol_sha256=sha(PROTOCOL))
    if cache is not None and cache.get("evidence_key") == fingerprint:
        return cache["evidence"]
    original, report = read_json(frozen), read_json(path)
    if not (original["stage"] == "select" and original["passed"] is True
            and original["run_id"] == report["parent"] == preconfirm.PARENT
            and original["solution_id"] == report["parent_id"] == digest(original["solution"])
            and original["solution"]["components"] == [report["config"]]
            and original["solution"]["inputs"] == report["inputs"]
            and report["config"]["id"] == CONTROL and report["seed"] == SEED
            and report["run_id"] == STUDY and report["split"] == [[0], 2]
            and report["stage"] == "preconfirm" and report["access_stage"] == "select"
            and report["complete"] is True and not report["git"]["status"]
            and all(report[k] == value for k, value in fingerprint.items() if k != "report_sha256")):
        raise ValueError("Unverified day-2 comparison")
    values = pd.read_csv(csv, index_col="search_id", dtype={"search_id": "string"},
                         keep_default_na=False, converters={k: float for k in ("pctr", *IDEAS)})
    rows = report["results"]
    if (set(rows) != set(IDEAS) or list(values) != ["pctr", *IDEAS]
            or not values.index.is_unique or "" in values.index
            or not values.ge(0).all().all() or not values.le(1 + 1e-12).all().all()
            or (paths.data == DATA and len(values) != EXPECTED[2])):
        raise ValueError("Invalid evaluation cohort")
    for key in ("prediction_sha256", "ndcg", "contact_recall"):
        if rows[CONTROL][key] != original["official"][key]:
            raise ValueError("Control changed")
    for name, row in rows.items():
        paired = preconfirm.paired(values[name], values[CONTROL])
        if (row["searches"] != len(values) or not 0 <= row["contact_recall"] <= 1
                or row["features"] != list(preconfirm.COLUMNS[name])
                or not np.allclose([row["ndcg"], row["E0"], row["delta"]],
                                   [values[name].mean(), values.pctr.mean(),
                                    values[name].mean() - values.pctr.mean()], atol=1e-12, rtol=0)
                or any(not np.allclose(row["paired"][k], v, atol=1e-12, rtol=0)
                       for k, v in paired.items())):
            raise ValueError(f"Inconsistent result: {name}")
    if preconfirm.recommend(rows, values) != report["recommendation"]:
        raise ValueError("Inconsistent recommendation")
    if cache is not None:
        cache.update(evidence_key=fingerprint, evidence=(report, values))
    return report, values


def signals(row):
    """Only small aggregate diagnostics go into SQLite. Keep full precision on disk."""
    return {name: [part["n"], part["delta"]] for name, part in row["vs_control"].items()
            if name in ("contact", "history_0", "history_1", "digits") and part["n"]}


def contrast(values, reference):
    if not values.index.equals(reference.index) or len(values) < 2:
        raise ValueError("Inconsistent cohorts")
    diff = values - reference
    return {"delta": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff)))}


def bootstrap(db, paths, cache=None):
    path = paths.file("comparison", STUDY)
    report, values = evidence(paths, cache)
    artifacts = {"report": str(path), "per_search": str(path.with_name("per_search.csv"))}
    summary = path.with_name("results.md")
    if summary.exists():
        artifacts["summary"] = str(summary)
    manifest = {k: v for k, v in report.items() if k != "results"}
    manifest.update(artifacts=artifacts, report_sha256=sha(path),
                    protocol=PROTOCOL.read_text(encoding="utf-8"))
    rows = report["results"]
    with db:
        # Preserve the original interpretation separately from later lead reviews.
        notes = ""
        if summary.exists():
            notes = "\n".join(line for line in summary.read_text(encoding="utf-8").splitlines()
                              if line.startswith(("**Рекомендация", "- **H")))
        db.execute("INSERT OR IGNORE INTO studies VALUES(?,?,?)",
                   (STUDY, report["recommendation"], notes))
        for name, (parent, sources, title) in IDEAS.items():
            run = f"{STUDY}-{name}"
            metrics = compact(rows[name], "adjusted")
            metrics["slices_vs_E11"] = signals(rows[name])
            if name == "H3":
                metrics["contrasts"] = {k: contrast(values[name], values[k]) for k in (parent, *sources)}
            old = db.execute("SELECT manifest,metrics FROM runs WHERE id=?", (run,)).fetchone()
            if old:
                if old["manifest"] != memory.encode(manifest):
                    raise ValueError("Already indexed a different report")
                # Backfill the original five rows in journals created before compact briefs.
                if old["metrics"] == memory.encode(compact(rows[name], "adjusted")):
                    db.execute("UPDATE runs SET metrics=? WHERE id=?", (memory.encode(metrics), run))
                elif old["metrics"] != memory.encode(metrics):
                    raise ValueError("Indexed metrics differ from the comparison")
                continue
            config = dict(report["config"], features=rows[name]["features"],
                          offset=name == "H4", trained_trees=rows[name]["trained_trees"])
            memory.insert_idea(db, name, parent, sources, title, STUDY, config)
            result = ("control" if name == CONTROL else
                      verdict(metrics, rows[CONTROL]["contact_recall"]))
            db.execute("""INSERT INTO runs(id,idea,status,manifest,metrics,verdict)
                          VALUES(?,?,'completed',?,?,?)""",
                       (run, name, memory.encode(manifest), memory.encode(metrics), result))
    return report["recommendation"]
