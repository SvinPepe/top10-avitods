from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from threading import Barrier
import unittest
from unittest.mock import patch

from avitods.config import read_json, save_json, sha
from experiments import adaptive, agents, cycle, history, memory, preconfirm, runner
from experiments.__main__ import main
from tests.test_preconfirm import SyntheticStudy


def proposal(trees):
    return dict(parent="E11", sources=[], hypothesis=f"Try {trees} trees",
                changes=dict(dict.fromkeys(agents.CHANGES["required"]), trees=trees))


def respond(stage, context):
    if stage == "plan":
        return dict(questions=[] if context["queue"] else ["4", "3"], reason="compare", topic="none")
    if stage == "propose":
        return proposal(int(context["question"]))
    if stage == "rank":
        return dict(ranking=[dict(id=name, priority=4, reason="simple") for name in context["queue"]])
    if stage == "review":
        return dict(decision="explore", conclusion="observed", next_step="check")
    raise AssertionError(stage)


class AdapterTest(unittest.TestCase):
    def test_auto_review_distinguishes_inherited_gain(self):
        m = dict(delta=0.002, se=0.001, contact_recall=0.56)
        def decision(verdict, delta):
            metrics = dict(m, contrasts={"parent": {"delta": delta}})
            return adaptive.review(dict(metrics=metrics, verdict=verdict))["decision"]

        self.assertEqual(decision("promising", -0.0001), "park")
        self.assertEqual(decision("recall_drop", 0.002), "park")
        self.assertEqual(decision("inconclusive", 0.0003), "explore")

    def test_structured_subprocess_offline(self):
        # Exercise the real stdin/file boundary without any Codex account or network.
        script = (
            "import sys, json, pathlib; "
            "p = pathlib.Path('answer.json'); "
            "ctx = json.loads(sys.stdin.buffer.read().splitlines()[-1]); "
            "p.write_text(json.dumps(dict(questions=[], reason=ctx['focus'])))"
        )
        with patch.object(agents, "command", return_value=[sys.executable, "-c", script]):
            response = agents.ask("plan", {"focus": "цены"})
            self.assertEqual(response, dict(questions=[], reason="цены"))
        with patch.object(agents, "command", return_value=[
            sys.executable, "-c", "from pathlib import Path; Path('answer.json').write_text('NaN')"
        ]), self.assertRaises(ValueError):
            agents.ask("plan", {})

    def test_cli_transport(self):
        def fake(cmd, *, cwd, input, **kwargs):
            self.assertNotIn("фокус", str(cmd))
            self.assertIn("read-only", cmd)
            self.assertIn("shell_tool", cmd)
            self.assertEqual(cmd[-1], "-")
            self.assertEqual(list(Path(cwd).iterdir()), [Path(cwd) / "schema.json"])
            schema = read_json(Path(cwd) / "schema.json")
            stage = next(k for k, v in agents.SCHEMAS.items() if v == schema)
            prompt = input.decode("utf-8")
            if stage == "batch" and agents.STEPS["critic"] in prompt:
                stage = "critic"
            if stage == "literature":
                self.assertIn("web_search=live", cmd)
                self.assertIn(agents.TOPICS["price"], prompt)
                self.assertNotIn("фокус", prompt)
                self.assertNotIn("E11", prompt)
            else:
                self.assertIn("web_search=disabled", cmd)
                self.assertIn("фокус", prompt)
            role = "researcher" if stage in ("batch", "propose", "literature") else "lead"
            model, effort = agents.PROFILES[role]
            self.assertIn(model, cmd)
            self.assertIn(f"model_reasoning_effort={effort}", cmd)
            save_json(Path(cwd) / "answer.json", {"stage": stage})
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(agents, "executable", return_value="codex"), patch(
                "subprocess.run", side_effect=fake):
            for stage in agents.STEPS:
                ctx = dict(focus="фокус", topic="price", web="live")
                self.assertEqual(agents.ask(stage, ctx)["stage"], stage)
        with self.assertRaises(ValueError):
            agents.command("propose", "live")

    def test_timeout_and_bad_response(self):
        with patch.object(agents, "executable", return_value="codex"), patch(
                "subprocess.run", side_effect=[subprocess.TimeoutExpired("codex", 1),
                                                subprocess.CompletedProcess([], 1, stderr=b"error: bad CLI")]):
            for error in ("timed out", "bad CLI"):
                with self.assertRaisesRegex(RuntimeError, error):
                    agents.ask("plan", {})

    def test_limits_and_ranking(self):
        for name, budget, patience in (("../x", 1, 2), ("x", -1, 2), ("x", 1, 0)):
            with self.assertRaises(ValueError):
                cycle.settings(name, "x", budget, patience, 2)
        snapshot = dict(queue=["a", "b"], ideas=[
            dict(id="a", config=dict(trees=5, depth=3, features=[])),
            dict(id="b", config=dict(trees=4, depth=3, features=[]))])
        answer = respond("rank", snapshot)
        self.assertEqual(cycle.prioritize(answer, snapshot)[0]["id"], "b")
        answer["ranking"][0]["priority"] = 5
        self.assertEqual(cycle.prioritize(answer, snapshot)[0]["id"], "a")
        for changes in (dict(priority=True), dict(priority=9), dict(id="b"),
                        dict(id="unseen"), dict(command="holdout")):
            bad = [dict(answer["ranking"][0], **changes), answer["ranking"][1]]
            with self.assertRaises(ValueError):
                cycle.prioritize(dict(ranking=bad), snapshot)


class CycleTest(SyntheticStudy):
    def setUp(self):
        super().setUp()
        with redirect_stdout(StringIO()), patch(
                "avitods.pipeline.git_state", return_value=dict(commit="fixture", status="")):
            preconfirm.run(history.STUDY, self.paths)
        self.db = self.enterContext(memory.journal(self.paths))

    def cli(self, *args):
        with redirect_stdout(StringIO()) as output:
            main(list(args), self.paths)
        return json.loads(output.getvalue())

    def test_adaptive_batch_reuse_and_cold_replay(self):
        def ask(stage, context):
            self.assertEqual((stage, context["slots"]), ("batch", 2))
            self.assertNotIn(str(self.root), json.dumps(context))
            self.assertIn("H2", next(i for i in context["ideas"] if i["id"] == "H3")["vs"])
            self.assertIn("pctr", context["formula_inputs"])
            variants = [dict(proposal(n), parent="H3") for n in (3, None)]
            variants[1]["changes"]["features"] = [*context["allowed_features"], "mul__pctr__robust_price"]
            return dict(reason="trees and interaction", reuse=[], proposals=variants)

        frozen = self.paths.file("select", preconfirm.PARENT)
        before = sha(frozen)
        with patch.object(agents, "ask", side_effect=ask), patch.object(
                runner, "load_train", wraps=runner.load_train) as loader, patch.object(
                preconfirm, "recommend", wraps=preconfirm.recommend) as verify, patch.object(
                preconfirm, "extra_features", wraps=preconfirm.extra_features) as extra:
            state = self.cli("cycle", "--id", "fast", "--focus", "trees", "--budget", "2")
        self.assertEqual((state["attempts"], state["calls"], state["reason"]), (2, 1, "budget"))
        loader.assert_called_once_with("select", "fast-r001", self.paths)
        verify.assert_called_once()
        self.assertEqual(extra.call_count, 2)
        self.assertTrue(all("target" not in c.args[0] for c in extra.call_args_list))
        first, second = state["rounds"]
        self.assertEqual(second["reused_from"], first["run"])
        self.assertIn("H3", second["result"]["metrics"]["contrasts"])
        cold = self.cli("run", second["selected"], "--run-id", "cold")
        self.assertEqual(cold["metrics"], second["result"]["metrics"])
        runs = self.paths.outputs / "research" / "runs"
        warm = read_json(runs / second["run"] / "report.json")["result"]
        self.assertIn("mul__pctr__robust_price", warm["features"])
        replay = read_json(runs / "cold" / "report.json")["result"]
        for key in ("prediction_sha256", "per_search_sha256", "vs_parent", "vs_control"):
            self.assertEqual(warm[key], replay[key])
        self.assertEqual(sha(frozen), before)
        self.assertFalse(self.paths.file("holdout").exists())
        self.assertFalse(self.paths.file("confirm", preconfirm.PARENT).exists())

    def test_planning_and_explicit_queue_need_no_extra_calls(self):
        plan = dict(reason="trees", proposals=[proposal(3), proposal(4)], reuse=[])
        with patch.object(agents, "ask", return_value=plan), patch.object(runner, "run", side_effect=AssertionError):
            state = self.cli("cycle", "--id", "p", "--focus", "trees")
        self.assertEqual((state["attempts"], state["calls"]), (0, 1))
        queue = self.cli("brief", "--compact")["queue"]
        self.assertEqual(queue, state["rounds"][0]["batch"])
        with patch.object(agents, "ask", side_effect=AssertionError), patch.object(
                agents, "executable", side_effect=AssertionError):
            cmd = ["cycle", "--id", "q", "--focus", "trees", "--budget", "1", "--ideas", *queue]
            self.assertEqual(self.cli(*cmd, "--dry-run")["max_calls"], 0)
            state = self.cli(*cmd)
            self.assertEqual((state["attempts"], state["calls"]), (1, 0))
            self.assertEqual(self.cli("brief", "--compact")["queue"], queue[1:])
            with self.assertRaisesRegex(ValueError, "already attempted"):
                self.cli("cycle", "--id", "repeat", "--focus", "x", "--ideas", queue[0])
        with patch.object(agents, "ask", return_value=dict(reason="reuse", proposals=[], reuse=queue[1:])):
            reused = self.cli("cycle", "--id", "next", "--focus", "trees")
            self.assertEqual(reused["rounds"][0]["selected"], queue[1])
        # Compare a child against its measured, non-historical parent. Detect tampering before fit.
        runner.propose(self.db, self.paths, dict(id="child", parent=queue[0], author="test",
                       hypothesis="depth", changes={"depth": 3}))
        child = self.cli("run", "child", "--run-id", "child1")
        self.assertIn(queue[0], child["metrics"]["contrasts"])
        csv = self.paths.outputs / "research" / "runs" / "q-r001" / "per_search.csv"
        csv.write_text("broken", encoding="utf-8")
        with patch.object(runner, "measure", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "parent scores"):
            self.cli("run", "child", "--run-id", "child2")

    def test_stagnation_redirect_and_hard_stop(self):
        stages = []

        def ask(stage, context):
            stages.append(stage)
            if stage == "critic":
                self.assertEqual((context["slots"], context["stale"]), (1, 2))
                self.assertTrue(any("review" in i for i in context["ideas"]))
                return dict(reason="redirect", proposals=[proposal(5)], reuse=[])
            return dict(reason="start", proposals=[proposal(3), proposal(4)], reuse=[])

        state = cycle.run(self.db, self.paths, cycle.settings("drift", "x", 5, 3), ask=ask)
        self.assertEqual(stages, ["batch", "critic"])
        self.assertEqual((state["reason"], state["attempts"]), ("patience", 3))
        self.assertEqual(state, cycle.show(self.db, "drift"))

    def test_batch_rejections_and_guard_on_reuse(self):
        bad = dict(proposal(5), parent="H4")
        bad["changes"]["features"] = ["phrase"]
        revert = dict(proposal(None), parent="H4")
        revert["changes"]["offset"] = False
        with patch.object(runner, "measure", side_effect=AssertionError):
            with patch.object(agents, "ask", return_value=dict(reason="x", proposals=[bad, revert], reuse=[])):
                state = self.cli("cycle", "--id", "bad", "--focus", "x", "--budget", "2")
                self.assertEqual(state["reason"], "no_candidates")
                self.assertIn("E11", state["rounds"][0]["suggestions"][1]["rejected"])
                with self.assertRaisesRegex(ValueError, "batch size"):
                    self.cli("cycle", "--id", "extra", "--focus", "x", "--budget", "1")
        cache = {}
        runner.run(self.db, self.paths, "H4", "one", cache=cache)
        save_json(self.paths.file("benchmark"), dict(available=[], inputs={}))
        with patch.object(runner, "measure", side_effect=AssertionError), self.assertRaises(PermissionError):
            runner.run(self.db, self.paths, "H4", "two", cache=cache)
        self.paths.file("comparison", history.STUDY).with_name("per_search.csv").write_text("bad")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            history.evidence(self.paths, cache)

    def test_bounded_memory(self):
        history.bootstrap(self.db, self.paths)
        for n in range(1, 51):
            runner.propose(self.db, self.paths, dict(id=f"t{n}", author="test", parent="E11",
                           hypothesis="a" * 5000, changes={"trees": n}))
            if n <= 40:
                memory.start(self.db, f"r{n}", f"t{n}", {"secret": "private"})
                memory.finish(self.db, f"r{n}", "failed", error="private traceback")
        with patch.object(memory, "brief", side_effect=AssertionError):
            summary = adaptive.compact(self.db)
        self.assertEqual((summary["counts"]["failed"], summary["pending"]), (40, 10))
        self.assertIn("t40", [i["id"] for i in summary["ideas"]])
        self.assertEqual(len(summary["queue"]), 4)
        self.assertLess(len(json.dumps(summary)), 8000)
        self.assertNotIn("private", json.dumps(summary))

    def test_planning_then_real_synthetic_fit(self):
        barrier = Barrier(2, timeout=5)

        def ask(stage, context):
            self.assertNotIn(str(self.root), json.dumps(context))
            self.assertNotIn("artifacts", json.dumps(context))
            if stage == "propose":
                barrier.wait()
            if stage == "review":
                self.assertIn("contact", context["result"]["slices"])
                self.assertEqual(context["remaining"], 0)
            return respond(stage, context)

        frozen = self.paths.file("select", preconfirm.PARENT)
        before = sha(frozen)
        with patch.object(agents, "ask", side_effect=ask) as calls:
            with patch.object(runner, "run", side_effect=AssertionError), patch.object(
                    agents, "executable", return_value="codex"):
                preview = self.cli("cycle", "--id", "ideas", "--focus", "x", "--researchers", "2", "--dry-run")
                self.assertEqual(preview["max_calls"], 5)
                calls.assert_not_called()
                self.assertFalse(memory.brief(self.db))
                plan = self.cli("cycle", "--id", "ideas", "--focus", "x", "--researchers", "2")
                self.assertEqual((plan["reason"], plan["attempts"]), ("planning_only", 0))
                self.assertEqual(plan["rounds"][0]["selected"], "ideas-r001-q2")
                self.assertEqual(calls.call_count, 4)
            actual = self.cli("cycle", "--id", "fit", "--focus", "x", "--budget", "1", "--researchers", "2")
            self.assertEqual(actual["reason"], "budget")
            self.assertEqual(actual["attempts"], 1)
            self.assertEqual(actual["calls"], 3)
            self.assertEqual(calls.call_count, 7)
            self.assertEqual(actual, self.cli("cycle-show", "fit"))
            self.assertEqual(actual["rounds"][0]["selected"], "ideas-r001-q2")
            self.assertIn("explore", "\n".join(memory.tree(memory.brief(self.db))))
            with self.assertRaisesRegex(ValueError, "already used"):
                self.cli("cycle", "--id", "FIT", "--focus", "x", "--budget", "100")
        self.assertFalse(self.paths.file("holdout").exists())
        self.assertEqual(before, sha(frozen))

    def test_no_progress_and_feedback(self):
        def ask(stage, context):
            if stage == "plan" and context["remaining"] == 4:
                self.assertTrue(any(i.get("review", {}).get("conclusion") == "observed"
                                    for i in context["ideas"]))
            return respond(stage, context)

        state = cycle.run(self.db, self.paths, cycle.settings("dry", "x", 5, 2, 2), ask=ask)
        self.assertEqual((state["attempts"], state["reason"]), (2, "patience"))
        self.assertEqual(state["calls"], 8)
        self.assertEqual(len({r["selected"] for r in state["rounds"]}), 2)

    def test_public_literature_and_off_switch(self):
        paper = dict(title="Fixture", url="https://example.org/paper", finding="idea", limitation="risk")

        def ask(stage, context):
            if stage == "plan":
                return dict(respond(stage, context), topic="price")
            if stage == "literature":
                self.assertEqual(context, {"topic": "price", "web": "live"})
                return dict(references=[paper])
            if stage == "propose":
                self.assertEqual(context["references"], [paper])
            if stage == "rank":
                pending = [i for i in context["ideas"] if i["id"] in context["queue"]]
                self.assertTrue(all(i["references"] == [paper] for i in pending))
            return respond(stage, context)

        def offline(stage, context):
            self.assertNotEqual(stage, "literature")
            if stage == "plan":
                self.assertFalse(context["topics"])
                return dict(reason="test", questions=["7"], topic="text")
            return respond(stage, context)

        state = cycle.run(self.db, self.paths, cycle.settings("web", "secret", 0, 1, 2, "live"), ask=ask)
        self.assertEqual((state["calls"], state["max_calls"]), (5, 5))
        self.assertEqual(cycle.show(self.db, "web")["rounds"][0]["references"], [paper])
        self.assertEqual(memory.brief(self.db)[-1]["references"], [paper])
        state = cycle.run(self.db, self.paths, cycle.settings("off", "x", 0, 1, 1, "disabled"), ask=offline)
        self.assertEqual((state["calls"], state["max_calls"]), (3, 3))
        self.assertEqual(memory.brief(self.db)[-1]["references"], [])
        for papers in ([paper, paper], [dict(paper, url="file:///tmp")], [{}]):
            with self.assertRaises(ValueError):
                memory.validate_references(papers)

    def test_no_viable_idea(self):
        def duplicate(stage, context):
            if stage == "propose":
                return proposal(200)
            return respond(stage, context)

        def rejected(stage, context):
            answer = respond(stage, context)
            for row in answer.get("ranking", []):
                row["priority"] = 0
            return answer

        with patch.object(runner, "run", side_effect=AssertionError):
            for name, ask in (("no_candidates", duplicate), ("all_rejected", rejected)):
                state = cycle.run(self.db, self.paths, cycle.settings(name, "x", 2, 1, 2), ask=ask)
                self.assertEqual((state["attempts"], state["reason"]), (0, name))

    def test_failure_charged_and_protected(self):
        options = cycle.settings("err", "x", 3, 2, 2)
        with patch.object(runner, "measure", side_effect=RuntimeError("bad fit")):
            with self.assertRaisesRegex(RuntimeError, "bad fit"):
                cycle.run(self.db, self.paths, options, ask=respond)
        state = cycle.show(self.db, "err")
        self.assertEqual((state["status"], state["attempts"]), ("failed", 1))
        self.assertIn("err-r001  failed", "\n".join(memory.tree(memory.brief(self.db))))
        with memory.worker(self.paths), self.assertRaisesRegex(RuntimeError, "busy"):
            cycle.run(self.db, self.paths, options, ask=respond)
        marker = self.paths.file("confirm", preconfirm.PARENT).with_suffix(".reserved")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        with self.assertRaisesRegex(PermissionError, "closed"):
            cycle.run(self.db, self.paths, options, ask=respond)

    def test_lead_stops(self):
        def stop(stage, context):
            answer = respond(stage, context)
            if stage == "review":
                answer["decision"] = "stop"
            return answer

        state = cycle.run(self.db, self.paths, cycle.settings("s", "x", 3, 2, 2), ask=stop)
        self.assertEqual((state["attempts"], state["reason"]), (1, "lead_stop"))

    def test_review_failure_preserves_completed_fit(self):
        def broken(stage, context):
            if stage == "review":
                raise RuntimeError("no answer")
            return respond(stage, context)

        with self.assertRaisesRegex(RuntimeError, "no answer"):
            cycle.run(self.db, self.paths, cycle.settings("lost", "x", 2, 2, 2), ask=broken)
        state = cycle.show(self.db, "lost")
        self.assertEqual((state["status"], state["calls"], state["attempts"]), ("failed", 5, 1))
        turn, = state["rounds"]
        self.assertIn("metrics", turn["result"])
        self.assertNotIn("review", turn)
        memory.review(self.db, turn["run"], "park", "manual", "inspect")
        self.assertIn("lost-r001  completed", "\n".join(memory.tree(memory.brief(self.db))))
