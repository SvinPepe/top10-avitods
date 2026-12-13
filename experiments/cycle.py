"""Bounded research loop. Only this controller decides when a fit is allowed."""
from concurrent.futures import ThreadPoolExecutor
import json
import re

from avitods.config import DATA, git_state, read_json
from . import adaptive, agents, formulas, history, memory, preconfirm, runner
from .roles import PROFILES


def settings(name, focus, budget, patience, researchers=None, web=None, *, batch_size=2, ideas=()):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", name) or not focus.strip():
        raise ValueError("Supply a cycle ID up to 40 characters and a nonempty focus")
    if budget < 0 or patience < 1 or researchers not in (None, 1, 2) or batch_size not in (1, 2):
        raise ValueError("Expected budget >= 0, patience >= 1 and batch size and researchers in 1..2")
    profiles = {k: list(v) for k, v in PROFILES.items()}
    if researchers is None and web in (None, "disabled"):
        if len({i.lower() for i in ideas}) != len(ideas):
            raise ValueError("Repeated idea")
        return dict(id=name, focus=focus, budget=budget, patience=patience,
                    mode="queue" if ideas else "adaptive", batch_size=batch_size, ideas=list(ideas),
                    web="disabled", max_calls=0 if ideas else max(1, budget), profiles=profiles)
    if ideas or batch_size != 2:
        raise ValueError("Batch options are incompatible with panel mode")
    researchers = researchers or 2
    web = web or "cached"
    if web not in agents.WEB_MODES:
        raise ValueError("Unsupported web mode")
    calls = 2 + researchers + int(web != "disabled")
    return dict(id=name, focus=focus, budget=budget, patience=patience, researchers=researchers,
                mode="panel", web=web, max_calls=calls * max(1, budget) + budget, profiles=profiles)


def preview(paths, options):
    runner.check_open(paths)
    history.evidence(paths)
    if options["mode"] == "panel":
        steps = ["plan"] + (["literature"] if options["web"] != "disabled" else []) + ["propose", "rank"]
    else:
        steps = [options["mode"]]
    return dict(options, status="preview", codex=agents.executable() if options["max_calls"] else None,
                steps=steps + (["run", "review"] if options["budget"] else []),
                clean_git=not git_state()["status"], attempts=0, calls=0)


def show(db, name):
    row = db.execute("SELECT state FROM cycles WHERE id=?", (name,)).fetchone()
    if not row:
        raise ValueError(f"Unknown cycle: {name}")
    return json.loads(row["state"])


def save(db, state):
    with db:
        db.execute("UPDATE cycles SET state=?, updated_utc=CURRENT_TIMESTAMP WHERE id=?",
                   (memory.encode(state), state["id"]))


def context(db, state):
    """Allowlist aggregate fields. Keep local paths, tracebacks and per-search rows private."""
    ideas = []
    queue = []
    for item in memory.brief(db):
        config = item["config"]
        spec = adaptive.spec(config)
        idea = dict(id=item["id"], parent=item["parent"], sources=item["sources"],
                    hypothesis=item["hypothesis"], config=spec, references=item["references"])
        if item["runs"]:
            last = item["runs"][-1]
            idea.update(status=last["status"], metrics=last["metrics"], verdict=last["verdict"])
            if last["reviews"]:
                idea["review"] = last["reviews"][-1]
        else:
            queue.append(item["id"])
        ideas.append(idea)
    return dict(focus=state["focus"], researchers=state["researchers"], queue=queue, ideas=ideas,
                remaining=state["budget"] - state["attempts"],
                allowed_features=preconfirm.TEXT + preconfirm.PRICE, formula_inputs=formulas.BASE,
                studies=[dict(s) for s in db.execute("SELECT * FROM studies")])


def fields(value, keys, strings=()):
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError(f"Expected fields {list(keys)}")
    for key in strings:
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"Expected nonempty {key}")


def register(db, paths, name, answer, papers, measured=None, role="researcher"):
    fields(answer, agents.SCHEMAS["propose"]["required"], ("parent", "hypothesis"))
    fields(answer["changes"], agents.CHANGES["required"])
    changes = {k: v for k, v in answer["changes"].items() if v is not None}
    proposal = dict(answer, id=name, author=PROFILES[role][0], changes=changes)
    try:
        if measured is not None:
            if (answer["parent"] not in measured or not isinstance(answer["sources"], list)
                    or any(not isinstance(s, str) or s not in measured for s in answer["sources"])):
                raise ValueError("Use measured parents and sources from the brief")
            parent = memory.get_idea(db, answer["parent"])["config"]
            config = runner.candidate(parent, changes)
            diff = set(config["features"]) ^ set(parent["features"])
            if len(diff) > 1 and any("__" in x for x in diff):
                raise ValueError("Isolate one derived feature per experiment")
            if len(adaptive.changes(config, parent)) != 1:
                raise ValueError("Change exactly one setting per adaptive proposal")
        runner.propose(db, paths, dict(proposal, references=papers))
    except ValueError as exc:
        return dict(proposal=proposal, rejected=str(exc))
    return dict(proposal=proposal, registered=name)


def prioritize(answer, snapshot):
    fields(answer, ["ranking"])
    rows = answer["ranking"]
    if not isinstance(rows, list):
        raise ValueError("Expected a ranking")
    for row in rows:
        fields(row, ["id", "priority", "reason"], ("id", "reason"))
        if type(row["priority"]) is not int or not 0 <= row["priority"] <= 5:
            raise ValueError("Invalid priority")
    if sorted(row["id"] for row in rows) != sorted(snapshot["queue"]):
        raise ValueError("Rank each pending idea exactly once")
    configs = {idea["id"]: idea["config"] for idea in snapshot["ideas"]}

    def order(row):
        spec = configs[row["id"]]
        return (-row["priority"], spec["trees"], spec["depth"], len(spec["features"]), row["id"])

    return sorted(rows, key=order)


def reserve_calls(db, state, count=1):
    if state["calls"] + count > state["max_calls"]:
        raise RuntimeError("Agent call budget exhausted")
    state["calls"] += count
    save(db, state)


def select(db, paths, state, turn, ask):
    snapshot = context(db, state)
    reserve_calls(db, state)
    topics = agents.TOPICS if state["web"] != "disabled" else {}
    plan = ask("plan", dict(snapshot, topics=topics))
    fields(plan, agents.SCHEMAS["plan"]["required"], ("reason", "topic"))
    topic = plan["topic"]
    if topic != "none" and topic not in agents.TOPICS:
        raise ValueError("Unknown literature topic")
    questions = plan["questions"]
    if (not isinstance(questions, list) or len(questions) > state["researchers"]
            or any(not isinstance(q, str) or not q.strip() for q in questions)):
        raise ValueError("Invalid research plan")
    turn.update(plan=plan, suggestions=[], references=[])
    if questions:
        if topic in topics:
            reserve_calls(db, state)
            answer = ask("literature", {"topic": topic, "web": state["web"]})
            fields(answer, ["references"])
            memory.validate_references(answer["references"])
            turn["references"] = answer["references"]
        snapshot["references"] = turn["references"]
        reserve_calls(db, state, len(questions))
        # Worker threads only exchange JSON. All SQLite writes stay on the main thread.
        with ThreadPoolExecutor(max_workers=len(questions)) as pool:
            jobs = [pool.submit(ask, "propose", dict(snapshot, question=q)) for q in questions]
            answers = [job.result() for job in jobs]
        runner.check_open(paths)
        for index, answer in enumerate(answers, 1):
            name = f"{turn['id']}-q{index}"
            turn["suggestions"].append(register(db, paths, name, answer, turn["references"]))
    snapshot = context(db, state)
    if not snapshot["queue"]:
        return "no_candidates"
    reserve_calls(db, state)
    turn["ranking"] = prioritize(ask("rank", snapshot), snapshot)
    winner = turn["ranking"][0]
    if not winner["priority"]:
        return "all_rejected"
    turn["selected"] = winner["id"]
    return None


def batch(db, paths, state, turn, ask):
    left = state["budget"] - state["attempts"]
    slots = min(state["batch_size"], left or state["batch_size"], state["patience"] - state["stale"])
    if state["mode"] == "queue":
        start = state["attempts"]
        return state["ideas"][start:start + slots]
    snapshot = adaptive.compact(db)
    stage = "batch"
    if not state.get("critic_used"):
        if state["stale"] >= 2:
            stage = "critic"
            slots = 1
            state["critic_used"] = True
        else:
            slots = min(slots, 2 - state["stale"])
    payload = dict(snapshot, focus=state["focus"], remaining=left, slots=slots, stale=state["stale"])
    turn.update(stage=stage, slots=slots, suggestions=[])
    reserve_calls(db, state)
    answer = ask(stage, payload)
    fields(answer, agents.BATCH["required"], ("reason",))
    reuse, proposals = answer["reuse"], answer["proposals"]
    if (not isinstance(reuse, list) or not isinstance(proposals, list)
            or len(reuse) + len(proposals) > slots or any(i not in snapshot["queue"] for i in reuse)
            or len(reuse) != len(set(reuse))):
        raise ValueError("Invalid batch size or pending IDs")
    runner.check_open(paths)
    turn["reason"] = answer["reason"]
    measured = {i["id"] for i in snapshot["ideas"] if "delta" in i}
    selected = []
    for name in reuse:
        parent = memory.get_idea(db, name)["parent"]
        if not db.execute("SELECT 1 FROM runs WHERE idea=? AND status='completed'", (parent,)).fetchone():
            turn["suggestions"].append(dict(id=name, rejected="Unmeasured parent"))
            continue
        selected.append(name)
    for index, proposal in enumerate(proposals, 1):
        name = f"{turn['id']}-q{index}"
        role = "lead" if stage == "critic" else "researcher"
        suggestion = register(db, paths, name, proposal, [], measured, role)
        turn["suggestions"].append(suggestion)
        if "registered" in suggestion:
            selected.append(name)
    return selected


def attempt(db, paths, state, turn, ask, cache):
    runner.check_open(paths)
    if git_state() != state["git"]:
        raise RuntimeError("Code changed during the research cycle")
    if state["attempts"] >= state["budget"]:
        raise RuntimeError("Training budget exhausted")
    state["attempts"] += 1
    turn["run"] = turn["id"]
    save(db, state)  # Charge before fitting. A failed fit is never retried implicitly.
    result = runner.run(db, paths, turn["selected"], turn["run"], cache=cache)
    report = read_json(paths.outputs / "research" / "runs" / turn["run"] / "report.json")
    turn["result"] = dict(idea=turn["selected"], verdict=result["verdict"], metrics=result["metrics"])
    if "reused_from" in report:
        turn["reused_from"] = report["reused_from"]
    delta = result["metrics"]["delta"]
    if result["verdict"] == "promising" and delta > state["best_delta"]:
        state.update(best_delta=delta, stale=0)
    else:
        state["stale"] += 1
    if state["mode"] == "panel":
        turn["result"]["slices"] = report["result"]["slices"]
        reserve_calls(db, state)
        review = ask("review", dict(context(db, state), result=turn["result"]))
    else:
        review = adaptive.review(result)
    fields(review, agents.SCHEMAS["review"]["required"], ("decision", "conclusion", "next_step"))
    if review["decision"] not in ("explore", "park", "stop", "retest"):
        raise ValueError("Invalid lead decision")
    memory.review(db, turn["run"], **review)
    turn["review"] = review
    if review["decision"] in ("stop", "retest"):
        return "lead_" + review["decision"]
    if state["attempts"] >= state["budget"]:
        return "budget"
    if state["stale"] >= state["patience"]:
        return "patience"
    return None


def run(db, paths, options, *, ask=None):
    if ask is None:
        ask = agents.ask
    with memory.worker(paths):
        runner.check_open(paths)
        if db.execute("SELECT 1 FROM runs WHERE status='running'").fetchone():
            raise RuntimeError("Resolve the interrupted run before starting a cycle")
        if db.execute("SELECT 1 FROM cycles WHERE id=?", (options["id"],)).fetchone():
            raise ValueError("Cycle ID already used. Inspect it with cycle-show")
        git = git_state()
        if options["budget"] and paths.data == DATA and git["status"]:
            raise PermissionError("Commit changes before real experiments")
        cache = {}
        history.bootstrap(db, paths, cache)
        if options["mode"] == "queue":
            for name in options["ideas"]:
                key = memory.get_idea(db, name)["id"]
                if db.execute("SELECT 1 FROM runs WHERE idea=?", (key,)).fetchone():
                    raise ValueError(f"{name} already attempted. Use run for explicit repeats")
        best = db.execute("""SELECT max(json_extract(metrics,'$.delta')) FROM runs
                             WHERE verdict='promising'""").fetchone()[0]
        state = dict(options, status="running", git=git, attempts=0, calls=0, stale=0,
                     best_delta=best or 0.0, rounds=[])
        with db:
            # Holding the exclusive worker lock proves that older controllers have exited.
            db.execute("""UPDATE cycles SET state=json_set(state,'$.status','interrupted')
                          WHERE json_extract(state,'$.status')='running'""")
            db.execute("INSERT INTO cycles(id,state) VALUES(?,?)", (state["id"], memory.encode(state)))
        try:
            reason = None
            while not reason:
                runner.check_open(paths)
                index = state["attempts"] + 1
                turn = dict(id=f"{state['id']}-r{index:03d}")
                state["rounds"].append(turn)
                if state["mode"] == "panel":
                    reason = select(db, paths, state, turn, ask)
                    if reason:
                        break
                    selected = [turn["selected"]]
                else:
                    selected = batch(db, paths, state, turn, ask)
                    turn["batch"] = selected
                if not selected:
                    reason = "no_candidates"
                    break
                first = turn["id"]
                for offset, name in enumerate(selected):
                    if offset:
                        turn = dict(id=f"{state['id']}-r{index + offset:03d}", batch_of=first)
                        state["rounds"].append(turn)
                    turn["selected"] = name
                    reason = (attempt(db, paths, state, turn, ask, cache) if state["budget"]
                              else "planning_only")
                    if reason:
                        break
            state.update(status="completed", reason=reason)
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                         reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            save(db, state)
        return state
