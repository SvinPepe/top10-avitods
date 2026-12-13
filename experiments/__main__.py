"""Local agent research loop, limited to day 0 -> day 2."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

from avitods.config import Paths
from . import agents, memory
from .roles import task


def main(argv=None, paths=Paths()):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("bootstrap", help="Verify and index preconfirm-001 without training")
    commands.add_parser("tree", help="Display lineage and outcomes")
    brief = commands.add_parser("brief", help="Return JSON for the next research cycle")
    brief.add_argument("--compact", action="store_true", help="Bounded day-2 summary for Codex")
    auto = commands.add_parser("cycle", help="Run a bounded research cycle via Codex CLI")
    auto.add_argument("--id", required=True)
    auto.add_argument("--focus", required=True)
    auto.add_argument("--budget", type=int, default=0, help="Maximum fit attempts, default 0")
    auto.add_argument("--batch-size", type=int, choices=[1, 2], default=2)
    auto.add_argument("--ideas", nargs="+", help="Only these pending IDs in order, no Codex calls")
    auto.add_argument("--researchers", type=int, choices=[1, 2], help="Opt in to the multi-step panel")
    auto.add_argument("--web", choices=agents.WEB_MODES,
                      help="Public literature search (cached/live enables panel mode)")
    auto.add_argument("--patience", type=int, default=2, help="Stop after N fits without progress")
    auto.add_argument("--dry-run", action="store_true", help="Preview only, no model calls or writes")
    commands.add_parser("cycle-show", help="Show the persisted decisions and budget").add_argument("id")
    commands.add_parser("stability", help="Replay selection on subsets of day 2 without fitting")
    replay = commands.add_parser("replay-candidate", help="Verify a research model using the standard day-2 evaluator")
    replay.add_argument("source")
    replay.add_argument("--run-id", required=True)
    commands.add_parser("freeze-candidate", help="Freeze a verified candidate, without training or opening day 3").add_argument("--run-id", required=True)
    agent = commands.add_parser("task", help="Render a subagent task as JSON, without launching it")
    agent.add_argument("role", choices=["lead", "researcher"])
    agent.add_argument("--name", required=True)
    agent.add_argument("--focus", required=True)
    proposal = commands.add_parser("propose", help="Register an immutable JSON hypothesis")
    proposal.add_argument("file", type=Path)
    execute = commands.add_parser("run", help="Fit one registered day-2 candidate")
    execute.add_argument("idea")
    execute.add_argument("--run-id", required=True)
    review = commands.add_parser("review", help="Append a lead decision")
    review.add_argument("run")
    review.add_argument("decision", choices=["explore", "park", "retest", "stop"])
    review.add_argument("--conclusion", required=True)
    review.add_argument("--next-step", required=True)
    interrupt = commands.add_parser("interrupt", help="Close a stale run after process failure")
    interrupt.add_argument("run")
    interrupt.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.action == "task":
        print(json.dumps(task(args.role, args.name, args.focus), ensure_ascii=False, indent=2))
        return
    if args.action == "cycle":
        from . import cycle
        options = cycle.settings(args.id, args.focus, args.budget, args.patience, args.researchers,
                                 args.web, batch_size=args.batch_size, ideas=args.ideas or ())
        if args.dry_run:
            print(json.dumps(cycle.preview(paths, options), ensure_ascii=False, indent=2))
            return
    with memory.journal(paths) as db:
        if args.action == "tree":
            print("\n".join(memory.tree(memory.brief(db))) or "Empty journal. Run bootstrap.")
            return
        if args.action == "cycle":
            result = cycle.run(db, paths, options)
        elif args.action == "stability":
            from .stability import audit
            result = audit(db, paths)
        elif args.action in ("replay-candidate", "freeze-candidate"):
            from . import promotion
            with memory.worker(paths):
                if args.action == "replay-candidate":
                    report = promotion.replay(db, paths, args.source, args.run_id)
                else:
                    report = promotion.freeze(db, paths, args.run_id)
            result = {k: report[k] for k in ("stage", "run_id", "passed")}
            result.update({k: report["official"][k] for k in ("ndcg", "contact_recall", "prediction_sha256")})
            if "solution_id" in report:
                result["solution_id"] = report["solution_id"]
        elif args.action == "cycle-show":
            from .cycle import show
            result = show(db, args.id)
        elif args.action == "brief" and args.compact:
            from .adaptive import compact
            print(json.dumps(compact(db), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            return
        elif args.action == "brief":
            result = dict(control="E11", split=[[0], 2],
                          studies=[dict(s) for s in db.execute("SELECT * FROM studies")],
                          ideas=memory.brief(db))
        elif args.action == "bootstrap":
            from .history import bootstrap
            result = dict(study="preconfirm-001", recommendation=bootstrap(db, paths))
        elif args.action == "review":
            memory.review(db, args.run, args.decision, args.conclusion, args.next_step)
            result = dict(run=args.run, decision=args.decision)
        elif args.action == "interrupt":
            with memory.worker(paths):
                memory.finish(db, args.run, "interrupted", error=args.reason)
            result = dict(run=args.run, status="interrupted")
        else:
            from . import runner
            if args.action == "propose":
                result = runner.propose(db, paths, json.loads(args.file.read_text(encoding="utf-8-sig")))
            else:
                with memory.worker(paths):
                    result = runner.run(db, paths, args.idea, args.run_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
