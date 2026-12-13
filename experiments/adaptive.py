"""Small day-2 handoff and deterministic screening. No model or data access."""
from collections import Counter
import json

from . import formulas, history, preconfirm


def spec(config):
    return {**({"comparison": config["comparison"]} if "comparison" in config else {}),
            **{k: config["params"][k] for k in ("depth", "learning_rate", "l2_leaf_reg")},
            **{k: config[k] for k in ("trees", "features", "offset")}}


def changes(config, base):
    original = spec(base)
    return {k: v for k, v in spec(config).items() if v != original.get(k)}


def compact(db):
    """Bound the prompt, not the journal. Never read manifests, paths or error text."""
    ideas = {}
    for row in db.execute("SELECT id,parent,hypothesis,config FROM ideas ORDER BY rowid"):
        ideas[row["id"]] = dict(row, config=json.loads(row["config"]))
    latest, completed = {}, {}
    counts = Counter()
    attention = []
    for row in db.execute("""
            SELECT r.id,r.idea,r.status,r.metrics,r.verdict,v.decision,v.conclusion,v.next_step
            FROM runs r LEFT JOIN reviews v ON v.rowid=(
                SELECT max(rowid) FROM reviews WHERE run=r.id)
            ORDER BY r.rowid"""):
        name = row["idea"]
        counts[row["verdict"] or row["status"]] += 1
        if not row["decision"] and row["id"] != f"{history.STUDY}-{name}":
            attention.append(row["id"])
        latest.pop(name, None)
        latest[name] = row
        if row["status"] == "completed":
            completed[name] = json.loads(row["metrics"])

    def merit(name):
        m, c = completed[name], ideas[name]["config"]
        return (-(m["delta"] - m["se"]), len(c["features"]), c["trees"], name)

    # Reserve room for different branches even after a long series of siblings.
    branches = {}
    for name, idea in ideas.items():
        parent = idea["parent"]
        branches[name] = branches.get(parent, name) if parent != history.CONTROL else name
    best = {}
    for name in sorted(completed, key=merit):
        r = latest[name]
        if (r["verdict"] in ("promising", "inconclusive") and completed[name]["delta"] > 0
                and r["decision"] not in ("stop", "park", "retest")):
            best.setdefault(branches[name], name)
    leads = list(best.values())[:3]
    recent = list(latest)[-3:]
    negative = [k for k, r in latest.items() if r["verdict"] in ("worse", "recall_drop")
                or r["verdict"] == "inconclusive" and completed[k]["delta"] < 0]
    failed = [k for k, r in latest.items() if r["status"] in ("failed", "interrupted")]
    pending = [k for k in ideas if k not in latest]
    queue = pending[-4:]
    show = dict.fromkeys([*history.IDEAS, *leads, *negative[-1:], *failed[-1:], *recent, *queue])
    cards = []
    for name in show:
        if name not in ideas:
            continue
        item = ideas[name]
        card = dict(id=name, parent=item["parent"],
                    config=changes(item["config"], ideas[history.CONTROL]["config"]))
        if name not in history.IDEAS:
            card["hypothesis"] = item["hypothesis"][:200]
        if name in latest:
            r = latest[name]
            card["outcome"] = r["verdict"] or r["status"]
            if r["decision"]:
                card["review"] = [r["decision"], r["conclusion"][:120], r["next_step"][:120]]
        if name in completed:
            m = completed[name]
            card.update(delta=round(m["delta"], 6), se=round(m["se"], 6),
                        recall=round(m["contact_recall"], 6))
            if m.get("slices_vs_E11"):
                card["slices"] = {k: [n, round(d, 6)] for k, (n, d) in m["slices_vs_E11"].items()}
            if m.get("contrasts"):
                card["vs"] = {k: [round(v["delta"], 6), round(v["se"], 6)]
                              for k, v in m["contrasts"].items()}
        cards.append(card)
    base = completed.get(history.CONTROL)
    return dict(control=history.CONTROL, split=[[0], 2], counts=dict(counts),
                baseline=({**spec(ideas[history.CONTROL]["config"]), "ndcg": round(base["ndcg"], 6),
                           "searches": base["searches"], "pctr": round(base["pctr"], 6)} if base else None),
                leads=leads, queue=queue, pending=len(pending), needs_review=attention[-3:],
                unreviewed=len(attention), ideas=cards, formula_inputs=formulas.BASE,
                allowed_features=preconfirm.TEXT + preconfirm.PRICE)


def review(result):
    m = result["metrics"]
    explore = result["verdict"] in ("promising", "inconclusive") and m["delta"] > m["se"]
    conclusion = f'{result["verdict"]}, Δ E11 {m["delta"]:+.6f}, Recall {m["contact_recall"]:.4f}'
    for parent, change in m.get("contrasts", {}).items():
        conclusion += f', Δ {parent} {change["delta"]:+.6f}'
        # A gain inherited from the parent is not evidence for the new change.
        explore = explore and change["delta"] > 0
    return dict(decision="explore" if explore else "park",
                conclusion=conclusion, next_step=("Проверить вклад компонента абляцией."
                                                  if explore else "Проверить другой механизм."))
