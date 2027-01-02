"""Tests for Pip the Owl orchestrator: minimal wakeups, DAG chains, file leases, and circuit breaker."""
from __future__ import annotations

import tempfile
import threading
import unittest
import json
from unittest import mock
from pathlib import Path

from critter_hq.orchestrator.engine import OfficeOrchestrator
from critter_hq.runners.cli_runner import RunResult
from critter_hq.store.db import CritterStore


class FakeRunner:
    def __init__(self, fail_agents: set[str] | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail_agents = fail_agents or set()

    def execute(self, *, agent, prompt, cwd, mode="read-only", model=None, effort="low", timeout_s=180, allow_high_cost=False) -> RunResult:
        self.calls.append({"agent": agent, "prompt": prompt, "mode": mode, "effort": effort})
        if agent in self.fail_agents:
            return RunResult(ok=False, agent=agent, model="fake", effort=effort, exit_code=1, duration_s=0.01, output="", stderr_tail="simulated failure")
        if "central advisor for this run" in prompt:
            output = "## Objective\nFix the request.\n## Steps\nEdit app.py.\n## Checks\nRun tests.\n## Risks\nCheck regressions."
        elif "STAGE 5 [review]" in prompt or "STAGE 6 [advisor]" in prompt:
            output = "APPROVED\nReviewed the requested changes."
        else:
            output = f"{agent} completed cleanly."
        return RunResult(ok=True, agent=agent, model="fake", effort=effort, exit_code=0, duration_s=0.02, output=output)


class TestOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "proj"
        self.ws.mkdir()
        (self.ws / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
        self.store = CritterStore(self.root / "orch.db")
        self.office = self.store.register_office("Proj", self.ws)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_swarm_keywords_route_edits_to_parallel_scouts(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        for keyword in ("SWARM", "zerg"):
            with self.subTest(keyword=keyword):
                _, tasks = orch.plan_tasks(office_id=self.office["office_id"],
                    objective=f"{keyword} this feature", strategy="smart", mode="edit")
                scouts = [t for t in tasks if t["title"].startswith("[scout]")]
                plan = next(t for t in tasks if t["title"].startswith("[plan]"))
                self.assertGreaterEqual(len(scouts), 2)
                self.assertTrue(all(not t["deps"] and t["mode"] == "read-only" for t in scouts))
                self.assertTrue({t["task_id"] for t in scouts}.issubset(plan["deps"]))
                self.assertEqual(len([t for t in tasks if t["mode"] == "edit"]), 1)

    def test_swarm_read_only_combines_parallel_findings(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        _, tasks = orch.plan_tasks(office_id=self.office["office_id"],
            objective="zerg this investigation", mode="read-only")
        self.assertEqual(len(tasks), 3)
        self.assertTrue(all(t["mode"] == "read-only" for t in tasks))
        self.assertTrue(all(not t["deps"] for t in tasks[:2]))
        self.assertEqual(set(tasks[2]["deps"]), {t["task_id"] for t in tasks[:2]})
        _, normal = orch.plan_tasks(office_id=self.office["office_id"],
            objective="Investigate swarming behavior", mode="read-only")
        self.assertEqual(len(normal), 1)

    def test_reuses_search_and_same_advisor_review_on_unchanged_workspace(self) -> None:
        from critter_hq.kg.query import build_tier0_search_dossier
        class ModelRunner(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                result.model = kwargs.get("model") or ""
                return result
        runner = ModelRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py behavior", mode="edit")
        with mock.patch("critter_hq.orchestrator.engine.snapshot_worktree", return_value="unchanged"), \
             mock.patch("critter_hq.orchestrator.engine.build_tier0_search_dossier", wraps=build_tier0_search_dossier) as search:
            result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(search.call_count, 1)
        plan = next(c for c in runner.calls if "central advisor for this run" in str(c["prompt"]))
        self.assertIn("Workspace evidence (reused)", str(plan["prompt"]))
        self.assertFalse(any("STAGE 6 [advisor]" in str(c["prompt"]) for c in runner.calls))
        final = next(t for t in result["tasks"] if t["title"].startswith("[advisor]"))
        self.assertTrue(final["result_summary"].startswith("APPROVED"))

    def test_workspace_change_forces_fresh_advisor_review(self) -> None:
        class ModelRunner(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                result.model = kwargs.get("model") or ""
                return result
        runner = ModelRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py behavior", mode="edit")
        with mock.patch("critter_hq.orchestrator.engine.snapshot_worktree", side_effect=["a", "a", "a", "b", "b", "c"]):
            result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        self.assertTrue(any("STAGE 6 [advisor]" in str(c["prompt"]) for c in runner.calls))

    def test_changed_workspace_refreshes_search_before_planning(self) -> None:
        from critter_hq.kg.query import build_tier0_search_dossier
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py behavior", mode="edit")
        count = 0
        def snapshot(_workspace):
            nonlocal count
            count += 1
            return "before" if count <= 2 else "after"
        with mock.patch("critter_hq.orchestrator.engine.snapshot_worktree", side_effect=snapshot), \
             mock.patch("critter_hq.orchestrator.engine.build_tier0_search_dossier", wraps=build_tier0_search_dossier) as search:
            result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(search.call_count, 2)
        plan = next(c for c in runner.calls if "central advisor for this run" in str(c["prompt"]))
        self.assertIn("Workspace evidence (refreshed)", str(plan["prompt"]))
        self.assertNotIn("Teammate handoff — [search]", str(plan["prompt"]))

    def test_unavailable_local_scout_does_not_block_advisor(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        calls = []
        def dispatch(**kwargs):
            calls.append(kwargs)
            prompt = kwargs["prompt"]
            if "central advisor for this run" in prompt:
                output = "## Objective\nFix app\n## Steps\nUpdate app\n## Checks\nTest\n## Risks\nReview"
            elif "STAGE 5 [review]" in prompt or "STAGE 6 [advisor]" in prompt:
                output = "APPROVED\nReviewed"
            else:
                output = "Analysis or edit completed."
            return RunResult(ok=True, agent=kwargs["provider"], model=kwargs["model_name"], effort=kwargs["eff_name"],
                             exit_code=0, duration_s=0.01, output=output)
        with mock.patch.object(orch, "_dispatch_once", side_effect=dispatch), \
             mock.patch("critter_hq.orchestrator.engine.try_optional_local_triage", return_value={"ok":False,"error":"LOCAL_BUSY","duration_s":0}) as local:
            result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        local.assert_called_once()
        scout = next(t for t in result["tasks"] if t["title"].startswith("[scout] qwen"))
        self.assertEqual(scout["status"], "failed")
        plan = next(call for call in calls if "central advisor for this run" in call["prompt"])
        self.assertIn("LOCAL_BUSY", plan["prompt"])
        self.assertFalse(any(call["provider"] == "qwen" for call in calls))

    def test_parallel_scouts_feed_advisor_before_single_editor(self) -> None:
        barrier = threading.Barrier(2, timeout=5)
        class ParallelRunner(FakeRunner):
            def execute(self, **kwargs):
                if "Read-only independent analysis." in kwargs["prompt"]:
                    barrier.wait()
                    result = super().execute(**kwargs)
                    result.output = "SCOUT_" + kwargs["agent"].upper()
                    return result
                return super().execute(**kwargs)
        runner = ParallelRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Implement app feature", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        plan = next(c for c in runner.calls if "central advisor for this run" in str(c["prompt"]))
        self.assertIn("SCOUT_QWEN", plan["prompt"])
        self.assertIn("SCOUT_GEMINI", plan["prompt"])
        self.assertEqual(len([t for t in tasks if t["mode"] == "edit"]), 1)
        self.assertTrue(all(t["mode"] == "read-only" for t in tasks if t["title"].startswith("[scout]")))

    def test_scout_failure_is_visible_to_advisor_without_blocking_core_work(self) -> None:
        class ScoutFailure(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                if kwargs["agent"] == "gemini" and "Read-only independent analysis." in kwargs["prompt"]:
                    return RunResult(ok=False, agent="gemini", model="fake", effort="low", exit_code=1,
                                     duration_s=0, output="", stderr_tail="SCOUT_UNAVAILABLE")
                return result
        runner = ScoutFailure()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Implement app feature", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        plan = next(c for c in runner.calls if "central advisor for this run" in str(c["prompt"]))
        self.assertIn("SCOUT_UNAVAILABLE", str(plan["prompt"]))
        scout = next(t for t in result["tasks"] if t["title"].startswith("[scout] gemini"))
        self.assertEqual(scout["status"], "failed")

    def test_advisor_pipeline_passes_evidence_to_same_advisor(self) -> None:
        class EvidenceRunner(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                prompt = kwargs["prompt"]
                if "central advisor for this run" in prompt:
                    result.output = "## Objective\nComplete objective.\n## Steps\nEDIT_MARKER\n## Checks\nTEST_MARKER\n## Risks\nRISK_MARKER"
                elif "STAGE 5 [review]" in prompt:
                    result.output = "APPROVED\nREVIEW_MARKER"
                elif "STAGE 6 [advisor]" in prompt:
                    result.output = "APPROVED\nFINAL_MARKER"
                elif kwargs["mode"] == "edit":
                    result.output = "IMPLEMENTATION_MARKER"
                return result
        runner = EvidenceRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix app.py behavior", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        plan = next(c for c in runner.calls if "central advisor for this run" in str(c["prompt"]))
        editor = next(c for c in runner.calls if c["mode"] == "edit")
        final = next(c for c in runner.calls if "STAGE 6 [advisor]" in str(c["prompt"]))
        self.assertEqual(plan["agent"], final["agent"])
        self.assertIn("[search] Workspace evidence", str(plan["prompt"]))
        self.assertIn("EDIT_MARKER", str(editor["prompt"]))
        for marker in ("EDIT_MARKER", "IMPLEMENTATION_MARKER", "REVIEW_MARKER", "[test]"):
            self.assertIn(marker, str(final["prompt"]))
        self.assertEqual(set(tasks[-1]["deps"]), {t["task_id"] for t in tasks[:-1]})

    def test_only_fast_review_disables_read_tools(self) -> None:
        task = {"mode": "read-only", "prompt": "Inspect the latest log and verify the failure."}
        for stage in ("analysis", "plan", "review", "advisor"):
            self.assertFalse(OfficeOrchestrator._is_context_only(task, stage))
        task["prompt"] = OfficeOrchestrator._FAST_REVIEW_HEADER + " Do NOT call tools."
        self.assertTrue(OfficeOrchestrator._is_context_only(task, "review"))

    def test_single_provider_review_discloses_independence_limit(self) -> None:
        oid = self.office["office_id"]
        self.store.update_office_settings(oid, {"providers": {"codex":{"enabled":False}, "gemini":{"enabled":False}, "claude":{"enabled":False}}})
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        review = next(t for t in result["tasks"] if t["title"].startswith("[review]"))
        self.assertIn("Review independence unavailable", review["result_summary"])
        final = next(c for c in runner.calls if "STAGE 6 [advisor]" in str(c["prompt"]))
        self.assertIn("Review independence unavailable", str(final["prompt"]))

    def test_advisor_fallback_keeps_planned_editor_and_separate_reviewer(self) -> None:
        runner = FakeRunner(fail_agents={"codex"})
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        tasks = result["tasks"]
        plan = next(t for t in tasks if t["title"].startswith("[plan]"))
        edit = next(t for t in tasks if t["title"].startswith("[edit]"))
        final = next(t for t in tasks if t["title"].startswith("[advisor]"))
        self.assertTrue(plan["assigned_agent"].startswith("gemini|"))
        self.assertTrue(final["assigned_agent"].startswith("gemini|"))
        self.assertTrue(edit["assigned_agent"].startswith("gemini|"))
        review = next(t for t in tasks if t["title"].startswith("[review]"))
        self.assertNotEqual(review["assigned_agent"].split('|')[0], edit["assigned_agent"].split('|')[0])

    def test_unstructured_advisor_plan_never_reaches_editor(self) -> None:
        class NoPlan(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                if "central advisor for this run" in kwargs["prompt"]:
                    result.output = "I will handle it."
                return result
        runner = NoPlan()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        self.assertFalse(any(c["mode"] == "edit" for c in runner.calls))
        final = next(t for t in result["tasks"] if t["title"].startswith("[advisor]"))
        self.assertEqual(final["status"], "failed")

    def test_selected_advisor_mode_keeps_advisor_pipeline(self) -> None:
        oid = self.office["office_id"]
        self.store.set_orchestrator_mode(oid, "llm-gemini")
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        _, tasks = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        self.assertEqual(len(tasks), 7)
        self.assertTrue(next(t for t in tasks if t["title"].startswith("[plan]"))["assigned_agent"].startswith("gemini|"))
        self.assertTrue(tasks[-1]["assigned_agent"].startswith("gemini|"))
        self.assertTrue(tasks[-1]["title"].startswith("[advisor]"))

    def test_paused_codex_does_not_duplicate_fallback_advisor_scout(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        runner = HeadlessCLIRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        with mock.patch.object(runner, 'codex_preflight', return_value='Codex paced'):
            _, tasks = orch.plan_tasks(office_id=self.office['office_id'], objective='Fix a problem', mode='edit')
        scouts = [t for t in tasks if t['title'].startswith('[scout]')]
        self.assertEqual([t['assigned_agent'].split('|')[0] for t in scouts], ['qwen'])
        self.assertTrue(any(t['title'].startswith('[plan]') for t in tasks))
        self.assertTrue(any(t['title'].startswith('[review]') for t in tasks))

    def test_healthy_distinct_advisor_keeps_parallel_paid_scout(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        runner = HeadlessCLIRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        with mock.patch.object(runner, 'codex_preflight', return_value=''):
            _, tasks = orch.plan_tasks(office_id=self.office['office_id'], objective='Fix a problem', mode='edit')
        self.assertEqual({t['assigned_agent'].split('|')[0] for t in tasks if t['title'].startswith('[scout]')}, {'qwen', 'gemini'})

    def test_advisor_receives_failed_test_and_cannot_approve(self) -> None:
        class OptimisticRunner(FakeRunner):
            pass
        runner = OptimisticRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix app.py behavior", mode="edit")
        with mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage",
                        return_value={"ok":False, "command":"tests", "output":"FAIL: REGRESSION_MARKER", "duration_s":0}):
            result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        self.assertFalse(any("STAGE 6 [advisor]" in str(c["prompt"]) for c in runner.calls))
        advisor_task = next(t for t in result["tasks"] if t["title"].startswith("[advisor]"))
        self.assertEqual(advisor_task["status"], "failed")
        self.assertIn("REGRESSION_MARKER", advisor_task["error_message"])

    def test_local_test_triage_supplements_raw_failures(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        test = next(t for t in tasks if t["title"].startswith("[test]"))
        failure = "FAIL: test_first\n" + "details " * 80 + "\nFAIL: test_second\nAssertionError"
        checks = [{"ok":False,"command":"tests","output":failure,"duration_s":1},
                  {"ok":True,"command":"tests","output":"Ran 2 tests\n\nOK","duration_s":1}]
        fix = RunResult(ok=True, agent="codex", model="fake", effort="low", exit_code=0, duration_s=1, output="fixed")
        with mock.patch.object(orch, "_dispatch_once", return_value=fix) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage", side_effect=checks), \
             mock.patch("critter_hq.orchestrator.engine.try_optional_local_triage", return_value={"ok":True,"output":"LOCAL_HINT"}) as local, \
             mock.patch("critter_hq.orchestrator.engine.get_git_diff_summary", return_value={"diff":""}):
            ok = orch._run_test_stage(office_id=oid, workspace=self.ws, task=test, settings=self.office["settings"],
                                      allow_high_cost=False, timeout_s=600, run_context={"objective":"Fix app.py", "last_editor_provider":"gemini"})
        self.assertTrue(ok)
        self.assertEqual(local.call_args.kwargs["timeout_s"], 8)
        prompt = dispatch.call_args.kwargs["prompt"]
        self.assertIn("LOCAL_HINT", prompt)
        self.assertIn("FAIL: test_first", prompt)
        self.assertIn("FAIL: test_second", prompt)
        self.assertIn("unverified", prompt)

    def test_test_repair_is_bounded_and_preserves_test_command(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix app.py", mode="edit")
        test = next(t for t in tasks if t["title"].startswith("[test]"))
        fix = RunResult(ok=True, agent="codex", model="fake", effort="low", exit_code=0,
                        duration_s=1, output="fixed")
        checks = [{"ok":False,"command":"python -m unittest test_app","output":"FAIL: regression","duration_s":1},
                  {"ok":True,"command":"python -m unittest test_app","output":"Ran 2 tests\n\nOK","duration_s":1}]
        with mock.patch.object(orch, "_dispatch_once", return_value=fix) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage", side_effect=checks), \
             mock.patch("critter_hq.orchestrator.engine.get_git_diff_summary", return_value={"diff":""}):
            ok = orch._run_test_stage(office_id=oid, workspace=self.ws, task=test, settings=self.office["settings"],
                                      allow_high_cost=False, timeout_s=600, run_context={"objective":"Fix app.py", "last_editor_provider":"gemini"})
        self.assertTrue(ok)
        self.assertEqual(dispatch.call_args.kwargs["timeout_s"], 150)
        self.assertIn("python -m unittest test_app", self.store.get_task(test["task_id"])["result_summary"])

    def test_report_is_brief_and_preserves_critical_outcome(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(
            objective="Correct the destination and verify it on screen",
            tasks=[{"title":"[test] Checks", "status":"completed", "result_summary":"Ran 65 tests in 3s\n\nOK"},
                   {"title":"[advisor] Final", "status":"failed", "error_message":
                    "CHANGES_REQUIRED: The destination is empty.\n" + "background detail " * 200 +
                    "\nNext steps: Fill the destination and verify it."}],
            succeeded=False, settings=self.office["settings"])
        self.assertIn("Incomplete", report)
        self.assertIn("destination is empty", report)
        self.assertIn("65 automated tests passed", report)
        self.assertIn("Fill the destination", report)
        self.assertNotIn("background detail", report)
        self.assertLess(len(report), 500)

    def test_report_explains_multiple_changes_and_limits_without_file_lists(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(objective="Improve calls", succeeded=True, settings=self.office["settings"], tasks=[
            {"title": "[edit] Calls", "status": "completed", "result_summary":
             "## What changed\n- Calls can now start with your confirmation.\n- Jarvis can process live call audio.\n"
             "## Verification\n- Eight simulated calls passed.\n## Remaining\n- A real phone call has not been tested."},
            {"title": "[test] Checks", "status": "completed", "result_summary": "Ran 8 tests in 1s\n\nOK"},
            {"title": "[advisor] Final", "status": "completed", "result_summary": "APPROVED\nThe requested controls are implemented."},
        ])
        self.assertIn("Calls can now start with your confirmation", report)
        self.assertIn("Jarvis can process live call audio", report)
        self.assertIn("8 automated tests passed", report)
        self.assertNotIn("**Still to verify:**", report)
        self.assertLess(len(report), 1000)

    def test_incomplete_report_explains_work_and_remaining_blockers(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(objective="Improve calls", succeeded=False, settings=self.office["settings"], tasks=[
            {"title": "[edit] Calls", "status": "completed", "result_summary":
             "## What changed\n- Added call controls for approved contacts.\n- Added support for live audio."},
            {"title": "[test] Checks", "status": "completed", "result_summary": "Ran 8 tests in 1s\n\nOK"},
            {"title": "[review] Calls", "status": "failed", "error_message":
             "CHANGES_REQUIRED:\n- Real calls cannot reach the service.\n- The caller is not verified.\nNext steps: Connect the service."},
            {"title": "[advisor] Final", "status": "failed", "error_message": "Review did not pass; advisor decision reuses the recorded findings."},
        ])
        self.assertIn("Incomplete", report)
        self.assertIn("Added call controls", report)
        self.assertIn("Added support for live audio", report)
        self.assertIn("Real calls cannot reach", report)
        self.assertIn("caller is not verified", report)
        self.assertIn("8 automated tests passed", report)

    def test_report_handles_legacy_file_oriented_changes_and_missing_details(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        legacy = orch._compose_pip_final_report(objective="Enable calls", succeeded=True, settings=self.office["settings"], tasks=[
            {"title": "[edit] Calls", "status": "completed", "result_summary":
             "Implemented live audio for outbound calls.\n\n### Changes\n- **[jarvis_phone.py](file:///E:/jarvis_phone.py)**:\n  - Updated a class."},
            {"title": "[review] Calls", "status": "completed", "result_summary": "APPROVED\nThe change is supported."},
        ])
        self.assertIn("Implemented live audio for outbound calls", legacy)
        self.assertNotIn("jarvis_phone.py", legacy)
        missing = orch._compose_pip_final_report(objective="Enable calls", succeeded=True, settings=self.office["settings"], tasks=[
            {"title": "[edit] Calls", "status": "completed", "result_summary": ""},
            {"title": "[review] Calls", "status": "completed", "result_summary": "APPROVED\nReviewed."},
        ])
        self.assertIn("did not provide a clear summary", missing)

    def test_report_prioritizes_actual_blocker_after_positive_first_sentence(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(objective="Enable calls", succeeded=False, settings=self.office["settings"], tasks=[
            {"title": "[review] Calls", "status": "failed", "error_message":
             "CHANGES_REQUIRED:\n- Controls exist in [phone.py](E:/phone.py:10). Real calls cannot reach the service.\n"
             "- Audio handling exists in [phone.py](E:/phone.py:20). Voice replies are not connected.\n"
             "Next steps: Connect the service."},
            {"title": "[advisor] Final", "status": "failed", "error_message": "Review did not pass; advisor decision reuses the recorded findings."},
        ])
        self.assertIn("Real calls cannot reach the service", report)
        self.assertIn("Voice replies are not connected", report)
        self.assertNotIn("phone.py", report)
        self.assertIn("Connect the service", report)

    def test_report_keeps_context_for_a_dependent_blocker_sentence(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(objective="Enable voice", succeeded=False, settings=self.office["settings"], tasks=[
            {"title": "[review] Voice", "status": "failed", "error_message":
             "CHANGES_REQUIRED:\n- Voice assets are optional. Without them, replies cannot be heard.\n"
             "Next steps: Install voice assets; run a live call."},
        ])
        self.assertIn("Voice assets are optional. Without them, replies cannot be heard.", report)
        self.assertIn("**Next:** Install voice assets", report)

    def test_single_agent_keeps_other_creatures_sleeping(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Inspect greet()", strategy="qwen-only")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertEqual([c["agent"] for c in runner.calls], ["qwen"])
        # Bolt (codex) and Nova (gemini) were never woken
        events = self.store.list_events_since(oid, after_seq=0, limit=200)
        woken_agents = {e["agent_id"] for e in events if e["event_type"] == "presence" and e["payload"]["state"] != "sleeping"}
        self.assertNotIn("codex", woken_agents)
        self.assertNotIn("gemini", woken_agents)
        # KG packet was injected automatically
        self.assertIn("Knowledge Graph Context Packet", str(runner.calls[0]["prompt"]))
        # Pip's spoken delegation line ("Hey Mochi..., can you grab this one?") appears verbatim in Lounge Chat
        pip_records = [m for m in self.store.list_messages(oid, limit=20) if m["sender"] == "Pip"]
        self.assertTrue(any("Hey Mochi" in m["body"] and "can you grab this one?" in m["body"] for m in pip_records))
        self.assertTrue(any(m["msg_type"] == "final_report" for m in pip_records))

    def test_review_without_verdict_is_not_success(self) -> None:
        class VagueReview(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                if "STAGE 5 [review]" in kwargs["prompt"]:
                    result.output = "Looks fine, but I did not check the requested behavior."
                return result
        orch = OfficeOrchestrator(self.store, runner=VagueReview())
        run, _ = orch.plan_tasks(office_id=self.office["office_id"], objective="Fix app.py", mode="edit")
        result = orch.execute_run(office_id=self.office["office_id"], run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("no explicit verdict" in t.get("error_message", "") for t in result["tasks"]))

    def test_approval_with_unwired_requirement_cannot_complete(self) -> None:
        class ContradictoryReviewer(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                if "STAGE 5 [review]" in kwargs["prompt"]:
                    result.output = ("APPROVED\nThe call controls exist.\n"
                                     "## Remaining Notes / Next Steps\n- Browser microphone is not wired to the call.\n"
                                     "- A real phone call was not tested.")
                return result
        runner = ContradictoryReviewer()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Implement calling with microphone", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        review = next(t for t in result["tasks"] if t["title"].startswith("[review]"))
        self.assertIn("not wired", review["error_message"])

    def test_approval_guard_ignores_manual_checks_but_detects_unwired_code(self) -> None:
        from critter_hq.orchestrator.engine import _unresolved_approval
        self.assertEqual(_unresolved_approval("APPROVED\n## Remaining\n- None."), "")
        self.assertIn("not wired", _unresolved_approval(
            "APPROVED\n## Remaining\n- No known issues, but audio is not wired."))
        # Honest headless/manual/live-browser/full-suite notes must NOT trigger false snags!
        self.assertEqual(_unresolved_approval(
            "APPROVED\n**Verification:** Automated tests passed. However, end-to-end verification on a physical phone has not been performed yet."), "")
        self.assertEqual(_unresolved_approval(
            "APPROVED\nThe focused test run passed (53 tests).\nLive browser verification and the full project test/evaluation suite were not run."), "")
        self.assertEqual(_unresolved_approval(
            "APPROVED\nWhen a video is opened, JARVIS reports that playback could not be verified (`completed_unverified`)."), "")
        self.assertEqual(_unresolved_approval("APPROVED\nTests were performed. No remaining work."), "")

    def test_positive_review_without_literal_approved_and_non_actionable_changes_required_do_not_snag(self) -> None:
        from critter_hq.orchestrator.engine import _parse_review_verdict, _is_genuine_review_blocker
        # Positive review missing the literal APPROVED header still parses as APPROVED
        self.assertEqual(_parse_review_verdict(
            "The supplied diff addresses both reported failures:\n- Directions requests now recognize named places and pass both endpoints to Google Maps."
        ), "APPROVED")
        # Pure refusal / non-check still returns empty (fails verdict check)
        self.assertEqual(_parse_review_verdict("Looks fine, but I did not check the requested behavior."), "")
        # Non-actionable diff-truncation / live-verification / unit-test-scope complaints are NOT genuine blockers
        self.assertFalse(_is_genuine_review_blocker(
            "CHANGES_REQUIRED:\n- The diff is truncated before the key hallway positioning.\n- Live browser verification and the full project test/evaluation suite were not run."
        ))
        # Real Bolt 3:13 PM output complaining about unit-test scope, truncated test output, and live browser check
        self.assertFalse(_is_genuine_review_blocker(
            "CHANGES_REQUIRED\n\n"
            "The reported failure remains unverified against the latest log. "
            "The available evidence says Google Maps left “Your location” as the start instead of loading the requested Home to Work route. "
            "The change makes that request dispatch directly, but its regression test checks only that the browser action was called; it does not confirm both route fields are populated. "
            "The test evidence also conflicts: one handoff reports 36 tests passed, while the supplied test output is truncated and doesn’t show results for the broader Maps suites.\n\n"
            "Next step: inspect the latest Maps log and verify the exact request in a live browser. "
            "If the route still leaves “Your location” as the start, fix the URL or browser interaction based on that evidence."
        ))
        # Real code / security / behavior bugs ARE genuine blockers
        self.assertTrue(_is_genuine_review_blocker(
            "CHANGES_REQUIRED:\n- Rename destinations that are relative paths can bypass the allowed-root check."
        ))
        self.assertTrue(_is_genuine_review_blocker(
            "CHANGES_REQUIRED:\n- The Maps check accepts any stale route and does not confirm that the displayed route matches the requested destination."
        ))
        # End-to-end: APPROVED + live browser caveat completes cleanly without a snag!
        class HonestReviewer(FakeRunner):
            def execute(self, **kwargs):
                result = super().execute(**kwargs)
                if "STAGE 5 [review]" in kwargs["prompt"]:
                    result.output = (
                        "APPROVED\n- Fixed Google Maps route matching.\n"
                        "- Live browser verification and the full project test/evaluation suite were not run.\n"
                        "Manual check: Run the request in a live JARVIS session to confirm Maps fills the fields."
                    )
                return result
        orch = OfficeOrchestrator(self.store, runner=HonestReviewer())
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix maps route matching", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "completed")
        msgs = self.store.list_messages(oid, limit=20)
        final_msg = next(m for m in msgs if m["msg_type"] == "final_report")
        # Completed reports stay crisp and noise-free without nagging 'Still to verify' caveat lists
        self.assertNotIn("**Still to verify:**", final_msg["body"])
        self.assertIn("**Outcome:**", final_msg["body"])

    def test_failed_report_separates_verified_work_from_unverified_and_next_step(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        raw = ("CHANGES_REQUIRED: Live verification has not been performed.\n"
               "### What is verified\n- Mobile UI has been implemented.\n- Automated tests passed.\n"
               "### What remains unverified\n- The real phone has not been tested.\n"
               "### Next steps\n1. Connect the phone and test the mobile panel.\n")
        report = orch._compose_pip_final_report(objective="Mobile control", succeeded=False, settings={}, tasks=[
            {"title": "[edit] Mobile", "mode": "edit", "status": "completed", "result_summary": "## What changed\n- Added a mobile menu."},
            {"title": "[advisor] Final", "status": "failed", "error_message": raw},
        ])
        self.assertIn("real phone has not been tested", report)
        self.assertIn("Connect the phone and test", report)
        unresolved = report.split("**Still unresolved:**", 1)[-1].split("**Next:**", 1)[0]
        self.assertNotIn("Automated tests passed", unresolved)
        self.assertNotIn("Mobile UI has been implemented", unresolved)

    def test_reviewer_fallback_does_not_return_to_editor(self) -> None:
        class ReviewFailure(FakeRunner):
            def execute(self, **kwargs):
                if kwargs['agent'] == 'codex' and 'STAGE 5 [review]' in kwargs['prompt']:
                    self.calls.append(kwargs)
                    return RunResult(False, 'codex', 'gpt-6-luna', 'low', 1, 0, '', 'unavailable')
                return super().execute(**kwargs)
        runner = ReviewFailure()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Implement a feature", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        editor = next(t for t in result["tasks"] if t["title"].startswith("[edit]"))
        review = next(t for t in result["tasks"] if t["title"].startswith("[review]"))
        self.assertEqual(editor["assigned_agent"].split('|')[0], 'gemini')
        # The active editor is excluded even when the preferred reviewer fails.
        self.assertNotEqual(review["assigned_agent"].split('|')[0], editor["assigned_agent"].split('|')[0])

    def test_review_fix_needs_independent_recheck(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix destination", mode="edit")
        task = next(t for t in tasks if t["title"].startswith("[review]"))
        def outcome(output, agent="codex"):
            return RunResult(ok=True, agent=agent, model="fake", effort="low", exit_code=0,
                             duration_s=0.01, output=output)
        responses = [outcome("CHANGES_REQUIRED: destination remains empty"),
                     outcome("Filled destination", "qwen"), outcome("CHANGES_REQUIRED: destination is still empty"),
                     RunResult(ok=False, agent="gemini", model="fake", effort="low", exit_code=1,
                               duration_s=0.01, output="", stderr_tail="could not fix")]
        with mock.patch.object(orch, "_dispatch_once", side_effect=responses) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage",
                        return_value={"ok": True, "command": "static", "output": "passed", "duration_s": 0}), \
             mock.patch("critter_hq.orchestrator.engine.get_git_diff_summary",
                        return_value={"changed_files": ["app.py"], "diff": "diff"}):
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id="codex",
                is_ephemeral=False, by_id={t['task_id']: t for t in tasks}, settings=self.office["settings"], effort_override=None,
                allow_high_cost=False, timeout_s=10,
                run_context={"objective": "Fix destination", "last_editor_provider": "qwen"})
        self.assertFalse(ok)
        self.assertEqual(dispatch.call_count, 3)
        self.assertEqual(dispatch.call_args_list[2].kwargs["mode"], "read-only")
        self.assertIn("destination is still empty", next(t for t in self.store.list_tasks(oid, run_id=run["run_id"]) if t["task_id"] == task["task_id"])["error_message"])

    def test_review_repair_receives_previous_failing_test(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Fix destination", mode="edit")
        def result(ok, output, agent):
            return RunResult(ok=ok, agent=agent, model="fake", effort="low", exit_code=0 if ok else 1,
                             duration_s=0.01, output=output, stderr_tail="" if ok else "could not fix")
        with mock.patch.object(orch, "_dispatch_once", side_effect=[result(True,"CHANGES_REQUIRED: bug","codex"),
                result(True,"applied repair","qwen"), result(False,"","gemini")]) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage",
                        return_value={"ok": False, "command": "tests", "output": "FAIL: regression in save button", "duration_s": 0}), \
             mock.patch("critter_hq.orchestrator.engine.get_git_diff_summary", return_value={"changed_files":[],"diff":""}):
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=next(t for t in tasks if t["title"].startswith("[review]")), presence_id="codex",
                 is_ephemeral=False, by_id={t['task_id']: t for t in tasks}, settings=self.office["settings"], effort_override=None,
                 allow_high_cost=False, timeout_s=10, run_context={"objective":"Fix destination"})
        self.assertFalse(ok)
        self.assertEqual(dispatch.call_count, 2)
        failed = next(t for t in self.store.list_tasks(oid, run_id=run["run_id"]) if t["title"].startswith("[review]"))
        self.assertIn("regression in save button", failed["error_message"])

    def test_read_only_review_cannot_launch_repair(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        run = self.store.create_run(oid, 'Review the code')
        task = self.store.create_task(run_id=run['run_id'], office_id=oid, title='[review] Code',
            prompt='Review', assigned_agent='codex|gpt-6-luna|low', mode='read-only')
        response = RunResult(True, 'codex', 'gpt-6-luna', 'low', 0, 0, 'CHANGES_REQUIRED: button is broken')
        with mock.patch.object(orch, '_dispatch_once', return_value=response) as dispatch:
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id='codex',
                is_ephemeral=False, by_id={task['task_id']: task}, settings=self.office['settings'],
                effort_override=None, allow_high_cost=False, timeout_s=10, run_context={})
        self.assertFalse(ok)
        self.assertEqual(dispatch.call_count, 1)
        self.assertIn('button is broken', self.store.get_task(task['task_id'])['error_message'])

    def test_five_stage_cannot_silently_override_read_only(self) -> None:
        oid = self.office['office_id']
        before = self.store.conn.execute('SELECT COUNT(*) FROM runs WHERE office_id=?', (oid,)).fetchone()[0]
        with self.assertRaisesRegex(ValueError, 'needs edit mode'):
            OfficeOrchestrator(self.store, runner=FakeRunner()).plan_tasks(
                office_id=oid, objective='Review code', strategy='5-stage', mode='read-only')
        after = self.store.conn.execute('SELECT COUNT(*) FROM runs WHERE office_id=?', (oid,)).fetchone()[0]
        self.assertEqual(before, after)

    def test_advisor_repairs_actionable_issue_and_checks_again(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        run, tasks = orch.plan_tasks(office_id=oid, objective='Fix destination', mode='edit')
        task = next(t for t in tasks if t['title'].startswith('[advisor]'))
        by_id = {t['task_id']: t for t in tasks}
        def outcome(output, agent='codex'):
            return RunResult(True, agent, 'fake', 'low', 0, 0, output)
        with mock.patch.object(orch, '_dispatch_once', side_effect=[outcome('CHANGES_REQUIRED: button is broken'),
                 outcome('Fixed button', 'gemini'), outcome('APPROVED\nVerified the button.')]) as dispatch, \
             mock.patch('critter_hq.orchestrator.engine.run_deterministic_test_stage',
                 return_value={'ok': True, 'command': 'tests', 'output': 'OK', 'duration_s': 0}), \
             mock.patch('critter_hq.orchestrator.engine.get_git_diff_summary', return_value={'changed_files': [], 'diff': ''}):
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id='codex',
                is_ephemeral=False, by_id=by_id, settings=self.office['settings'], effort_override=None,
                allow_high_cost=False, timeout_s=10, run_context={'objective': 'Fix destination'})
        self.assertTrue(ok)
        self.assertEqual([call.kwargs['mode'] for call in dispatch.call_args_list], ['read-only', 'edit', 'read-only'])

    def test_advisor_does_not_spend_on_repair_when_only_phone_testing_is_missing(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        _, tasks = orch.plan_tasks(office_id=oid, objective='Implement mobile access', mode='edit')
        task = next(t for t in tasks if t['title'].startswith('[advisor]'))
        response = RunResult(True, 'codex', 'fake', 'low', 0, 0,
                             'CHANGES_REQUIRED: Testing on a physical phone has not been performed.')
        with mock.patch.object(orch, '_dispatch_once', return_value=response) as dispatch:
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id='codex',
                is_ephemeral=False, by_id={t['task_id']: t for t in tasks}, settings=self.office['settings'],
                effort_override=None, allow_high_cost=False, timeout_s=10, run_context={})
        # Pure manual/physical-device verification caveats neither waste a repair call nor emit a false snag!
        self.assertTrue(ok)
        self.assertEqual(dispatch.call_count, 1)
        self.assertTrue(self.store.get_task(task['task_id'])['result_summary'].startswith('APPROVED'))

    def test_stop_during_repair_does_not_start_retest_or_review(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        _, tasks = orch.plan_tasks(office_id=oid, objective='Fix destination', mode='edit')
        task = next(t for t in tasks if t['title'].startswith('[review]'))
        def dispatch(**kwargs):
            if kwargs['mode'] == 'edit':
                orch.stop_office_runs(oid)
                return RunResult(True, 'gemini', 'fake', 'low', 0, 0, 'Partial fix')
            return RunResult(True, 'codex', 'fake', 'low', 0, 0, 'CHANGES_REQUIRED: button is broken')
        with mock.patch.object(orch, '_dispatch_once', side_effect=dispatch) as dispatch_mock, \
             mock.patch('critter_hq.orchestrator.engine.run_deterministic_test_stage') as check:
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id='codex',
                is_ephemeral=False, by_id={t['task_id']: t for t in tasks}, settings=self.office['settings'],
                effort_override=None, allow_high_cost=False, timeout_s=10, run_context={})
        self.assertFalse(ok)
        self.assertEqual(dispatch_mock.call_count, 2)
        check.assert_not_called()

    def test_contradictory_recheck_cannot_approve_repair(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        run, tasks = orch.plan_tasks(office_id=oid, objective='Fix destination', mode='edit')
        task = next(t for t in tasks if t['title'].startswith('[review]'))
        def outcome(output, agent='codex'):
            return RunResult(True, agent, 'fake', 'low', 0, 0, output)
        with mock.patch.object(orch, '_dispatch_once', side_effect=[outcome('CHANGES_REQUIRED: button is broken'),
                 outcome('Fixed button', 'gemini'), outcome('APPROVED\nThe button handler is still not wired.')]), \
             mock.patch('critter_hq.orchestrator.engine.run_deterministic_test_stage',
                 return_value={'ok': True, 'command': 'tests', 'output': 'OK', 'duration_s': 0}), \
             mock.patch('critter_hq.orchestrator.engine.get_git_diff_summary', return_value={'changed_files': [], 'diff': ''}):
            ok = orch._run_single_task(office_id=oid, workspace=self.ws, task=task, presence_id='codex',
                is_ephemeral=False, by_id={t['task_id']: t for t in tasks}, settings=self.office['settings'],
                effort_override=None, allow_high_cost=False, timeout_s=10, run_context={'objective': 'Fix destination'})
        self.assertFalse(ok)
        self.assertIn('not wired', self.store.get_task(task['task_id'])['error_message'])

    def test_full_pipeline_repairs_a_real_behavioral_gap(self) -> None:
        """Exercise the scheduler, real file writes, real tests, and bounded review loop without model spend."""
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        app = self.ws / 'app.py'
        app.write_text("def can_use(role):\n    return role == 'desktop'\n", encoding='utf-8')
        (self.ws / 'test_app.py').write_text(
            "import unittest\nfrom app import can_use\n"
            "class AccessTests(unittest.TestCase):\n"
            " def test_desktop_remains_allowed(self): self.assertTrue(can_use('desktop'))\n", encoding='utf-8')
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office['office_id']
        run, _ = orch.plan_tasks(office_id=oid, objective='Allow mobile users to access the control', mode='edit')
        calls = []
        def dispatch(**kwargs):
            prompt = kwargs['prompt']
            calls.append((kwargs['provider'], kwargs['mode'], prompt))
            if 'Address these exact blocking review issues' in prompt:
                app.write_text("def can_use(role):\n    return role in ('desktop', 'mobile')\n", encoding='utf-8')
                output = 'Enabled mobile access.'
            elif 'Independently re-review' in prompt:
                output = 'APPROVED\nVerified mobile and desktop are allowed.' if "'mobile'" in app.read_text() else 'CHANGES_REQUIRED: mobile access is broken'
            elif 'STAGE 5 [review]' in prompt:
                output = 'CHANGES_REQUIRED: mobile access is broken. The endpoint rejects mobile users.'
            elif 'STAGE 6 [advisor]' in prompt:
                output = 'APPROVED\nMobile access is verified.'
            elif 'central advisor for this run' in prompt:
                output = '## Objective\nAllow mobile.\n## Steps\nImplement access.\n## Checks\nTest access.\n## Risks\nKeep desktop working.'
            elif kwargs['mode'] == 'edit':
                app.write_text("def can_use(role):\n    return role == 'desktop'\n", encoding='utf-8')
                output = '## What changed\n- Updated access.\n## Verification\n- Desktop test.\n## Remaining\n- None.'
            else:
                output = 'Existing desktop access is restricted.'
            return RunResult(True, kwargs['provider'], kwargs['model_name'], kwargs['eff_name'], 0, 0.01, output)
        with mock.patch.object(orch, '_dispatch_once', side_effect=dispatch), \
             mock.patch('critter_hq.orchestrator.engine.try_optional_local_triage', return_value={'ok': False, 'error': 'unavailable', 'duration_s': 0}):
            result = orch.execute_run(office_id=oid, run_id=run['run_id'])
        self.assertEqual(result['status'], 'completed')
        namespace = {}
        exec(app.read_text(encoding='utf-8'), namespace)
        self.assertTrue(namespace['can_use']('desktop'))
        self.assertTrue(namespace['can_use']('mobile'))
        self.assertTrue(any('Address these exact blocking review issues' in call[2] for call in calls))
        self.assertTrue(any('Independently re-review' in call[2] for call in calls))

    def test_stop_does_not_start_fallback_or_overwrite_cancelled_status(self) -> None:
        class StopRunner(FakeRunner):
            def execute(self, **kwargs):
                self.calls.append(kwargs)
                orch.stop_office_runs(oid)
                return RunResult(ok=False, agent=kwargs["agent"], model="fake", effort="local",
                                 exit_code=130, duration_s=0, output="", stderr_tail="Stopped by Boss.")
        runner = StopRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="rename label", strategy="qwen-only", mode="edit")
        result = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(len(runner.calls), 1)
        self.assertTrue(all(t["status"] in ("completed", "cancelled") for t in result["tasks"]))

    def test_edits_use_low_effort_paid_worker_with_local_fallback(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        oid = self.office["office_id"]
        _, complex_tasks = orch.plan_tasks(office_id=oid, objective="Add phone call capabilities to Jarvis and integrate microphone audio", mode="edit")
        self.assertTrue(next(t for t in complex_tasks if t["title"].startswith("[edit]"))["assigned_agent"].startswith("gemini|"))
        self.assertTrue(next(t for t in complex_tasks if t["title"].startswith("[edit]"))["assigned_agent"].endswith(("|medium", "|high")))
        _, simple_tasks = orch.plan_tasks(office_id=oid, objective="rename label", mode="edit")
        self.assertTrue(next(t for t in simple_tasks if t["title"].startswith("[edit]"))["assigned_agent"].startswith("gemini|"))
        self.assertTrue(next(t for t in simple_tasks if t["title"].startswith("[edit]"))["assigned_agent"].endswith("|medium"))
        self.store.update_office_settings(oid, {"providers": {"gemini": {"enabled": False}, "codex": {"enabled": False}}})
        _, fallback_tasks = orch.plan_tasks(office_id=oid, objective="rename label", mode="edit")
        self.assertTrue(next(t for t in fallback_tasks if t["title"].startswith("[edit]"))["assigned_agent"].startswith("qwen|"))

    def test_auto_read_only_review_starts_paid_without_local_delay(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        _, tasks = orch.plan_tasks(office_id=self.office["office_id"], objective="Review this implementation", mode="read-only")
        self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0]["assigned_agent"].startswith("codex|"))
        self.assertTrue(tasks[0]["assigned_agent"].endswith("|low"))

    def test_chain_hands_upstream_output_to_reviewer(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Verify greet()", strategy="qwen-then-gemini")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertEqual([c["agent"] for c in runner.calls], ["qwen", "gemini"])
        self.assertIn("TEAMMATE HANDOFF", str(runner.calls[1]["prompt"]))
        self.assertIn("qwen completed cleanly.", str(runner.calls[1]["prompt"]))

    def test_stop_keeps_worker_lease_until_worker_releases_it(self) -> None:
        oid = self.office["office_id"]
        self.assertTrue(self.store.acquire_leases(oid, "task_a", "qwen", ["app.py"])[0])
        OfficeOrchestrator(self.store, runner=FakeRunner()).stop_office_runs(oid)
        self.assertFalse(self.store.acquire_leases(oid, "task_b", "codex", ["app.py"])[0])
        self.store.release_leases(oid, "task_a")
        self.assertTrue(self.store.acquire_leases(oid, "task_b", "codex", ["app.py"])[0])

    def test_file_leases_prevent_conflicts(self) -> None:
        oid = self.office["office_id"]
        ok1, c1 = self.store.acquire_leases(oid, "task_a", "qwen", ["app.py"])
        self.assertTrue(ok1)
        self.assertEqual(c1, [])
        ok2, c2 = self.store.acquire_leases(oid, "task_b", "codex", ["app.py"])
        self.assertFalse(ok2)
        self.assertTrue(any("app.py" in c for c in c2))
        self.store.release_leases(oid, "task_a")
        ok3, _ = self.store.acquire_leases(oid, "task_b", "codex", ["app.py"])
        self.assertTrue(ok3)

    def test_circuit_breaker_trips_at_three_attempts(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Retry test", strategy="qwen-only")
        tid = tasks[0]["task_id"]
        for _ in range(3):
            self.store.update_task(tid, increment_attempts=True)
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "failed")
        self.assertEqual(self.store.get_task(tid)["status"], "circuit_broken")
        self.assertEqual(len(runner.calls), 0)

    def test_dynamic_subagents_spawn_distinct_critters_and_despawn(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="Explore and check risks", strategy="spawn-subagents")
        self.assertEqual(len(tasks), 2)
        res = orch.execute_run(office_id=oid, run_id=run["run_id"], spawn_as_subagents=True)
        self.assertEqual(res["status"], "completed")
        events = self.store.list_events_since(oid, after_seq=0, limit=200)
        spawned = [e["payload"]["profile"]["creature_name"] for e in events if e["event_type"] == "worker_spawned"]
        despawned = [e["agent_id"] for e in events if e["event_type"] == "worker_despawned"]
        self.assertEqual(len(spawned), 2)
        self.assertEqual(len(set(spawned)), 2)  # Each sub-agent has its own unique person name!
        self.assertEqual(len(despawned), 2)
        # Permanent crew remains intact after ephemeral sub-agents leave
        remaining = [p for p in self.store.get_office_presence(oid) if not p["profile"]["is_ephemeral"]]
        self.assertEqual(len(remaining), 5)

    def test_auto_edit_uses_planner_blueprint_then_mochi(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(
            office_id=oid,
            objective="i want luna and terra for codex and move subagent option to pip tab",
            strategy="auto",
            mode="edit",
        )
        # Default edits start locally, then run tests and an independent review.
        # Wave 1: [edit] with local Qwen
        # Wave 2: [test] orchestrator (0-token fast targeted CI)
        # Wave 3: [review] independent verifier (Bolt/Codex) — keeping scarce Claude in reserve!
        titles = [t["title"] for t in tasks]
        self.assertEqual(len(tasks), 8)
        self.assertEqual([title.split("]")[0] + "]" for title in titles],
                         ["[search]", "[scout]", "[scout]", "[plan]", "[edit]", "[test]", "[review]", "[advisor]"])
        edit_prov = next(t for t in tasks if t["title"].startswith("[edit]"))["assigned_agent"].split("|")[0]
        rev_prov = next(t for t in tasks if t["title"].startswith("[review]"))["assigned_agent"].split("|")[0]
        self.assertEqual(edit_prov, "gemini")
        self.assertEqual(rev_prov, "codex")

        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        edit_calls = [c for c in runner.calls if c["mode"] == "edit"]
        self.assertEqual(len(edit_calls), 1)
        self.assertEqual(edit_calls[0]["agent"], edit_prov)

        # Explicit '5-stage' strategy still wakes all 3 agents in parallel Wave 1 -> Mochi edit -> test -> review
        _, tasks_5 = orch.plan_tasks(
            office_id=oid,
            objective="i want luna and terra for codex and move subagent option to pip tab",
            strategy="5-stage",
            mode="edit",
        )
        wave1_agents = {t["assigned_agent"].split("|")[0] for t in tasks_5 if not t["deps"]}
        self.assertEqual(wave1_agents, {"orchestrator", "qwen", "gemini"})

        # Explicit 'edit' mode is never silently downgraded to read-only.
        run_q, tasks_q = orch.plan_tasks(
            office_id=oid,
            objective="tell me the commands to run jarvis",
            strategy="auto",
            mode="edit",
        )
        self.assertTrue(any(t["mode"] == "edit" for t in tasks_q))

        # Pure questions in read-only mode go straight to paid Nova/Bolt (no auto-downgrade to local Qwen).
        _, tasks_ro = orch.plan_tasks(
            office_id=oid,
            objective="tell me the commands to run jarvis",
            strategy="auto",
            mode="read-only",
        )
        self.assertEqual(len(tasks_ro), 1)
        self.assertEqual(tasks_ro[0]["mode"], "read-only")
        self.assertTrue(tasks_ro[0]["assigned_agent"].startswith(("gemini|", "codex|")))
        self.assertTrue(tasks_ro[0]["assigned_agent"].endswith("|medium"))

    def test_5stage_edit_escalates_automatically_when_mochi_fails(self) -> None:
        # Simulate Mochi (qwen) failing — Pip must automatically escalate [search] and [edit] to Tier 2 paid agent!
        runner = FakeRunner(fail_agents={"gemini"})
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix greet() in app.py", strategy="5-stage", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        # Edit tried qwen first, then escalated automatically to Nova (gemini) before Bolt (codex)!
        edit_agents = [c["agent"] for c in runner.calls if c["mode"] == "edit"]
        self.assertEqual(edit_agents[:2], ["gemini", "codex"])
        edit_task = next(t for t in res["tasks"] if t["title"].startswith("[edit]"))
        self.assertTrue(edit_task["assigned_agent"].startswith("codex|"))
        msgs = [m["body"] for m in self.store.list_messages(oid, limit=40)]
        self.assertTrue(any("Escalating [edit]" in m for m in msgs))

        # When both paid agents are disabled, solo Mochi still works with preloaded file slices!
        self.store.update_office_settings(oid, {"providers": {"codex": {"enabled": False}, "gemini": {"enabled": False}}})
        runner_ok = FakeRunner()
        orch2 = OfficeOrchestrator(self.store, runner=runner_ok)
        run2, tasks2 = orch2.plan_tasks(office_id=oid, objective="Fix greet() in app.py", strategy="qwen-only", mode="edit")
        self.assertEqual(len(tasks2), 1)
        res2 = orch2.execute_run(office_id=oid, run_id=run2["run_id"])
        self.assertEqual(res2["status"], "completed")
        self.assertIn("PRELOADED FILE SLICES", str(runner_ok.calls[-1]["prompt"]))

    def test_crew_reports_to_pip_and_pip_posts_final_report(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="tell me how to run app.py", strategy="auto", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        msgs = self.store.list_messages(oid, limit=20)
        # Crew reported concisely to Pip, and Pip posted the final report to Boss!
        handoffs = [m for m in msgs if m["msg_type"] == "worker_done" and m["recipient"] == "Pip"]
        self.assertGreaterEqual(len(handoffs), 1)
        self.assertIn("Hey Pip", handoffs[-1]["body"])
        last_msg = msgs[-1]
        self.assertEqual(last_msg["sender"], "Pip")
        self.assertEqual(last_msg["recipient"], "Boss")
        self.assertEqual(last_msg["msg_type"], "final_report")

    def test_deterministic_loopback_callback_fires_on_completion(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import json as _json
        import threading as _threading

        received: list[dict] = []
        tokens: list[str] = []

        class _Hook(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                tokens.append(self.headers.get("X-LocalAI-Token", ""))
                received.append(_json.loads(self.rfile.read(n).decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            def log_message(self, *a):
                return

        srv = HTTPServer(("127.0.0.1", 0), _Hook)
        port = srv.server_address[1]
        t = _threading.Thread(target=srv.handle_request, daemon=True)
        t.start()
        try:
            orch = OfficeOrchestrator(self.store, runner=FakeRunner())
            oid = self.office["office_id"]
            # Non-localhost callback must be rejected (SSRF guard)
            with self.assertRaises(ValueError):
                orch.submit_prompt_async(
                    office_id=oid, objective="hi", callback_url="https://example.com/hook"
                )
            run, _ = orch.plan_tasks(office_id=oid, objective="explain app.py", strategy="auto", mode="read-only")
            res = orch.execute_run(
                office_id=oid,
                run_id=run["run_id"],
                callback_url=f"http://127.0.0.1:{port}/api/critterhq/callback",
                callback_token="jarvis-test-token",
            )
            t.join(timeout=5)
            self.assertEqual(res["status"], "completed")
            self.assertEqual(len(received), 1)
            self.assertEqual(tokens[0], "jarvis-test-token")
            self.assertEqual(received[0]["event"], "run_completed")
            self.assertEqual(received[0]["run_id"], run["run_id"])
            self.assertTrue(bool(received[0]["completed_at"]))
        finally:
            srv.server_close()

    def test_pip_fallback_report_never_truncates_mid_word(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        oid = self.office["office_id"]
        long_text = ("This is a complete verification sentence with clear findings. " * 25).strip()
        report = orch._compose_pip_final_report(
            objective="Verify report formatting",
            tasks=[
                {
                    "assigned_agent": "gemini|gemini-4-hydrogen|low",
                    "title": "[edit] Sample",
                    "status": "completed",
                    "result_summary": long_text,
                    "error_message": "",
                },
                {
                    "assigned_agent": "claude|claude-sonnet-5-5|low",
                    "title": "[review] Sample",
                    "status": "completed",
                    "result_summary": "APPROVED\n- All checks passed cleanly.",
                    "error_message": "",
                },
            ],
            succeeded=True,
            settings=self.office["settings"],
            workspace_path=str(self.office["workspace_path"]),
        )
        self.assertIn("All checks passed cleanly", report)
        self.assertNotIn("Team Notes", report)
        self.assertLess(len(report), 500)
        self.assertNotIn("senten…", report)

    def test_adaptive_complex_task_passes_cost_policy_end_to_end(self) -> None:
        from critter_hq.core.policy import validate_cost_policy

        class _PolicyCheckedRunner(FakeRunner):
            def execute(self, **kwargs):
                validate_cost_policy(kwargs["agent"], kwargs["effort"], kwargs.get("allow_high_cost", False))
                return super().execute(**kwargs)

        runner = _PolicyCheckedRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        # Default office has allow_high_cost=False and adaptive_effort=True
        run, tasks = orch.plan_tasks(
            office_id=oid,
            objective="Investigate performance latency bottleneck and refactor the worker pipeline",
            strategy="auto",
            mode="edit",
        )
        self.assertTrue(next(t for t in tasks if t["title"].startswith("[edit]"))["assigned_agent"].startswith("gemini|gemini-helium|high"))
        self.assertTrue(next(t for t in tasks if t["title"].startswith("[review]"))["assigned_agent"].endswith("|medium"))
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")

        # Explicit allow_high_cost=False caps complex paid workers at medium effort.
        run_cap, tasks_cap = orch.plan_tasks(
            office_id=oid,
            objective="Investigate performance latency bottleneck and refactor the worker pipeline",
            strategy="auto",
            mode="edit",
            allow_high_cost=False,
        )
        self.assertTrue(next(t for t in tasks_cap if t["title"].startswith("[edit]"))["assigned_agent"].endswith("|medium"))
        res_cap = orch.execute_run(office_id=oid, run_id=run_cap["run_id"], allow_high_cost=False)
        self.assertEqual(res_cap["status"], "completed")

    def test_runtime_quota_429_triggers_cooldown_and_auto_reroute(self) -> None:
        from critter_hq.runners.cli_runner import RunResult

        class _QuotaFailRunner(FakeRunner):
            def execute(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs["agent"] == "qwen" and kwargs["mode"] == "edit":
                    return RunResult(ok=False, agent="qwen", model="local-agent", effort="local", exit_code=1,
                                     duration_s=0.1, output="", stderr_tail="local worker unavailable")
                if kwargs["agent"] == "gemini":
                    return RunResult(
                        ok=False, agent="gemini", model=kwargs.get("model") or "gemini-4-hydrogen",
                        effort=kwargs.get("effort") or "low", exit_code=1, duration_s=0.1,
                        output="", stderr_tail="HTTP 429: You hit your usage limit. Resets in 3h.",
                    )
                return RunResult(
                    ok=True, agent=kwargs["agent"], model=kwargs.get("model") or "local-agent",
                    effort=kwargs.get("effort") or "local", exit_code=0, duration_s=0.1,
                    output=("## Objective\nFix request\n## Steps\nEdit app\n## Checks\nRun tests\n## Risks\nReview changes"
                            if "central advisor for this run" in kwargs["prompt"] else "APPROVED\nRerouted cleanly."),
                )

        runner = _QuotaFailRunner()
        # Live telemetry reports healthy initially, then Gemini throws a runtime 429!
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix the login validation check", strategy="auto", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertIn("gemini", orch._quota_cooldowns)
        msgs = [m["body"] for m in self.store.list_messages(oid, limit=30)]
        self.assertTrue(any("Quota guard" in m for m in msgs))
        # On the very next run, proactive guard skips Gemini completely!
        runner2 = FakeRunner()
        orch.runner = runner2
        run2, tasks2 = orch.plan_tasks(office_id=oid, objective="Fix another bug in app.py", strategy="auto", mode="edit")
        self.assertNotEqual(tasks2[0]["assigned_agent"].split("|")[0], "gemini")

    def test_follow_up_chain_stays_in_selected_chat(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        oid = self.office["office_id"]
        first, _ = orch.plan_tasks(office_id=oid, objective="Make the header red")
        second, _ = orch.plan_tasks(
            office_id=oid, objective="Use blue instead", follow_up_to=first["run_id"]
        )
        third, tasks = orch.plan_tasks(
            office_id=oid, objective="Also add a footer", follow_up_to=second["run_id"]
        )
        self.assertIn("Make the header red", third["objective"])
        self.assertIn("Use blue instead", third["objective"])
        self.assertEqual(third["objective"].count("Treat these requests as one task"), 1)
        self.assertTrue(third["objective"].endswith("Also add a footer"))
        self.assertIn(third["objective"], tasks[0]["prompt"])
        other = self.store.create_thread(oid, "Other")
        with self.assertRaises(ValueError):
            orch.plan_tasks(
                office_id=oid, objective="Continue", thread_id=other["thread_id"],
                follow_up_to=first["run_id"],
            )

    def test_group_chat_threads_keep_isolated_lightweight_memory(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]

        t_speed = self.store.create_thread(oid, "Freefall Speed", topic="KV-cache tuning", avatar_emoji="⚡")
        t_ui = self.store.create_thread(oid, "UI Polish", topic="Theme colors", avatar_emoji="🎨")

        # Turn 1 inside "Freefall Speed"
        r1, _ = orch.plan_tasks(
            office_id=oid, objective="Explain start_mic latency", strategy="auto", mode="read-only", thread_id=t_speed["thread_id"]
        )
        orch.execute_run(office_id=oid, run_id=r1["run_id"])

        # Turn 2 inside "Freefall Speed" MUST receive lightweight memory from Turn 1
        runner.calls.clear()
        r2, _ = orch.plan_tasks(
            office_id=oid, objective="Now apply the second option", strategy="auto", mode="read-only", thread_id=t_speed["thread_id"]
        )
        orch.execute_run(office_id=oid, run_id=r2["run_id"])
        self.assertTrue(runner.calls)
        speed_prompt = runner.calls[0]["prompt"]
        self.assertIn("Recent Group Chat Memory — #Freefall Speed", speed_prompt)
        self.assertIn("Explain start_mic latency", speed_prompt)

        # Turn 1 inside "UI Polish" must NOT see "Freefall Speed" memory!
        runner.calls.clear()
        r3, _ = orch.plan_tasks(
            office_id=oid, objective="What CSS colors are used?", strategy="auto", mode="read-only", thread_id=t_ui["thread_id"]
        )
        orch.execute_run(office_id=oid, run_id=r3["run_id"])
        ui_prompt = runner.calls[0]["prompt"]
        self.assertNotIn("Freefall Speed", ui_prompt)
        self.assertNotIn("Explain start_mic latency", ui_prompt)

        # Memory stays strictly lightweight (<= 750 chars) and strips noisy Pip status chatter
        self.store.post_message(office_id=oid, thread_id=t_speed["thread_id"], sender="Pip", msg_type="chat", body="Hey Mochi (local-agent), can you grab this one?")
        self.store.post_message(office_id=oid, thread_id=t_speed["thread_id"], sender="Pip", msg_type="chat", body="🧪 [test] failed (scripts/ci.py)")
        mem = self.store.build_thread_memory(oid, t_speed["thread_id"], max_chars=750)
        self.assertLessEqual(len(mem), 750)
        self.assertNotIn("Hey Mochi", mem)
        self.assertNotIn("🧪 [test] failed", mem)

        # Bug-diagnosis read-only questions route to paid Nova/Bolt (medium) instead of 4B Mochi
        _, diag_tasks = orch.plan_tasks(
            office_id=oid,
            objective="The UI is mismatched in the floor plan where agents are not aligned, please check.",
            strategy="auto",
            mode="read-only",
        )
        self.assertEqual(diag_tasks[0]["mode"], "read-only")
        self.assertTrue(diag_tasks[0]["assigned_agent"].startswith(("gemini|", "codex|")))
        self.assertTrue(diag_tasks[0]["assigned_agent"].endswith("|medium"))

    def test_follow_up_retains_failure_and_exact_error_without_crew_noise(self) -> None:
        oid = self.office["office_id"]
        self.store.post_message(office_id=oid, sender="Boss", msg_type="boss",
            body="Set up alerts.\nExact terminal output:\nHTTP 429: rate limit exceeded")
        self.store.post_message(office_id=oid, sender="Pip", msg_type="escalation",
            subject="Run Snag Report", body="Incomplete. Notification delivery failed.\nNext: check the subscription.")
        for _ in range(45):
            self.store.post_message(office_id=oid, sender="Pip", msg_type="chat", body="Worker status chatter")
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        run, tasks = orch.plan_tasks(office_id=oid, objective="It still doesn't work", mode="read-only")
        orch.execute_run(office_id=oid, run_id=run["run_id"])
        prompt = str(runner.calls[0]["prompt"])
        self.assertIn("HTTP 429: rate limit exceeded", prompt)
        self.assertIn("Notification delivery failed", prompt)
        self.assertIn("Next: check the subscription", prompt)
        self.assertNotIn("Worker status chatter", prompt)
        self.assertEqual(tasks[0]["mode"], "read-only")
        self.assertTrue(tasks[0]["assigned_agent"].startswith("gemini|"))

    def test_read_only_review_and_diagnosis_do_not_start_edit_pipeline(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        oid = self.office["office_id"]
        for objective in ("Why did that bug happen?", "Review the code for problems"):
            _, tasks = orch.plan_tasks(office_id=oid, objective=objective, mode="read-only")
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["mode"], "read-only")

    def test_read_only_troubleshooting_uses_available_capable_provider(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        _, tasks = orch.plan_tasks(office_id=self.office["office_id"], objective="There are no messages", mode="read-only")
        self.assertTrue(tasks[0]["assigned_agent"].startswith(("gemini|", "codex|")))
        self.assertTrue(tasks[0]["assigned_agent"].endswith("|medium"))

    def test_missing_dependency_cannot_dispatch_or_report_success(self) -> None:
        oid = self.office["office_id"]
        run = self.store.create_run(oid, "Implement the requested feature")
        task = self.store.create_task(run_id=run["run_id"], office_id=oid, title="Implement",
            prompt="Implement", assigned_agent="qwen|local-agent|local", mode="edit", deps=["missing"])
        runner = FakeRunner()
        result = OfficeOrchestrator(self.store, runner=runner).execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.store.get_task(task["task_id"])["status"], "failed")
        self.assertEqual(runner.calls, [])

    def test_cyclic_dependencies_cannot_report_success(self) -> None:
        oid = self.office["office_id"]
        run = self.store.create_run(oid, "Implement the requested feature")
        first = self.store.create_task(run_id=run["run_id"], office_id=oid, title="First",
            prompt="First", assigned_agent="qwen|local-agent|local", deps=["placeholder"])
        second = self.store.create_task(run_id=run["run_id"], office_id=oid, title="Second",
            prompt="Second", assigned_agent="qwen|local-agent|local", deps=[first["task_id"]])
        self.store.conn.execute("UPDATE tasks SET deps_json = ? WHERE task_id = ?", (json.dumps([second["task_id"]]), first["task_id"]))
        self.store.conn.commit()
        runner = FakeRunner()
        result = OfficeOrchestrator(self.store, runner=runner).execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(all(task["status"] == "failed" for task in result["tasks"]))
        self.assertEqual(runner.calls, [])

    def test_troubleshooting_answer_keeps_complete_commands_and_next_question(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        answer = "Instructions:\n" + ("A specific useful explanation.\n" * 35) + "Run: command --option\nDid it work?"
        report = orch._compose_pip_final_report(objective="help", tasks=[{
            "mode": "read-only", "result_summary": answer}], succeeded=True, settings={})
        self.assertEqual(report, answer)

    def test_smart_strategy_tier_adaptive_and_quota_balanced(self) -> None:
        runner = FakeRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]

        # Tier 1 Simple -> 2 tasks (1 medium-effort paid call + 0-tok CI)
        _, t_simple = orch.plan_tasks(office_id=oid, objective="Fix typo in button label", strategy="smart", mode="edit")
        self.assertEqual([t["title"].split()[0] for t in t_simple], ["[edit]", "[test]"])
        self.assertTrue(t_simple[0]["assigned_agent"].endswith("|medium"))

        # Questions in smart strategy use paid agents (no auto-downgrade to local Qwen)
        _, t_qa = orch.plan_tasks(office_id=oid, objective="what does app.py do?", strategy="smart", mode="edit")
        self.assertEqual(len(t_qa), 1)
        self.assertEqual(t_qa[0]["mode"], "read-only")
        self.assertTrue(t_qa[0]["assigned_agent"].startswith(("gemini|", "codex|")))
        self.assertTrue(t_qa[0]["assigned_agent"].endswith("|medium"))

        # Tier 2 Moderate -> 3 tasks (edit + 0-tok CI + cross-model review)
        _, t_mod = orch.plan_tasks(
            office_id=oid,
            objective="Add a dark mode toggle switch in settings and persist the theme preference",
            strategy="smart",
            mode="edit",
        )
        self.assertEqual([t["title"].split()[0] for t in t_mod], ["[edit]", "[test]", "[review]"])

        # Quota-Balanced distribution: when Codex has >=15% more 5h quota remaining than Gemini, Bolt leads [edit] and Nova reviews!
        bal_quotas = {
            "gemini": {"available": True, "five_hour": {"remaining_percent": 50.0}},
            "codex": {"available": True, "five_hour": {"remaining_percent": 90.0}},
            "claude": {"available": True, "five_hour": {"remaining_percent": 20.0}},
        }
        orch_bal = OfficeOrchestrator(self.store, runner=FakeRunner(), quota_provider=lambda: bal_quotas)
        _, t_bal = orch_bal.plan_tasks(
            office_id=oid,
            objective="Add a dark mode toggle switch in settings and persist the theme preference",
            strategy="smart",
            mode="edit",
        )
        self.assertTrue(t_bal[0]["assigned_agent"].startswith("codex|"))
        self.assertTrue(t_bal[2]["assigned_agent"].startswith("gemini|"))
        self.assertIn("NEVER reject solely because untouched files, a truncated tail of a large diff, or a physical device", t_bal[2]["prompt"])

    def test_autonomous_multi_wave_continuation_loops_until_goal_complete(self) -> None:
        from critter_hq.orchestrator.engine import _is_long_running_objective, _parse_continuation_decision
        self.assertTrue(_is_long_running_objective("Train it with way more data until proven to work and simulate prompts"))
        self.assertTrue(_is_long_running_objective("continue working towards the end goal of getting the project completed"))
        self.assertFalse(_is_long_running_objective("Fix typo in button label"))
        parsed = _parse_continuation_decision(
            "NEXT_SUBTASK: Build live prompt simulation harness\n"
            "SCOPE: jarvis_sim.py, test_sim.py\n"
            "INSTRUCTIONS: Hook into JARVIS router and replay 100 prompts across all tool categories."
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Build live prompt simulation harness")
        self.assertEqual(_parse_continuation_decision("GOAL_COMPLETE\nEverything requested is done."), [])

        class MultiWaveRunner(FakeRunner):
            enable_continuation = True

            def __init__(self):
                super().__init__()
                self.cont_calls = 0

            def execute(self, **kwargs):
                res = super().execute(**kwargs)
                p = str(kwargs.get("prompt") or "")
                if "STAGE [continue]" in p:
                    self.cont_calls += 1
                    if self.cont_calls == 1:
                        res.output = (
                            "NEXT_SUBTASK: Expand simulation suite to all tool categories\n"
                            "SCOPE: app.py\n"
                            "INSTRUCTIONS: Add multi-category simulation checks and fix remaining gaps."
                        )
                    else:
                        res.output = "GOAL_COMPLETE"
                elif kwargs.get("mode") == "edit":
                    wave_tag = "Wave 2 multi-category simulation" if "CONTINUATION WAVE 2" in p else "Wave 1 initial parser fix"
                    res.output = f"## What changed\n- Completed {wave_tag}.\n\n## How to use\n1. Run python -m unittest.\n"
                return res

        runner = MultiWaveRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(
            office_id=oid,
            objective="Take your time, build a full simulation harness and train with way more data until proven to work",
            strategy="smart",
            mode="edit",
        )
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertEqual(runner.cont_calls, 2)
        edit_tasks = [t for t in res["tasks"] if t["title"].startswith("[edit]")]
        self.assertEqual(len(edit_tasks), 2)
        self.assertIn("Wave 2:", edit_tasks[1]["title"])
        # Alternating paid agents across waves
        self.assertNotEqual(edit_tasks[0]["assigned_agent"].split("|")[0], edit_tasks[1]["assigned_agent"].split("|")[0])
        msgs = self.store.list_messages(oid, limit=30)
        final_msg = next(m for m in msgs if m["msg_type"] == "final_report")
        self.assertIn("Wave 1 initial parser fix", final_msg["body"])
        self.assertIn("Wave 2 multi-category simulation", final_msg["body"])

    def test_pip_report_includes_how_to_use_even_on_snag(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        ed_out = (
            "## What changed\n- Added Tailscale mobile control panel.\n\n"
            "## How to use\n1. Run `.\\start_jarvis.ps1 -TailscaleMobile`.\n2. Scan the QR code on your iPhone.\n\n"
            "## Verification\n- 6/6 tests passed.\n"
        )
        snag_report = orch._compose_pip_final_report(
            objective="Mobile control panel",
            succeeded=False,
            settings=self.office["settings"],
            tasks=[
                {"title": "[edit] Mobile panel", "mode": "edit", "status": "completed", "result_summary": ed_out},
                {"title": "[test] CI", "status": "completed", "result_summary": "Ran 6 tests in 1s\n\nOK"},
                {"title": "[review] Mobile panel", "status": "failed", "error_message": "CHANGES_REQUIRED:\n- Physical iPhone not verified."},
            ],
        )
        self.assertIn("**How to use it:**", snag_report)
        self.assertIn("start_jarvis.ps1 -TailscaleMobile", snag_report)

        # Also verify fallback extraction for trailing "To start ..." PowerShell blocks
        trailing_out = (
            "## What changed\n- Enabled remote mobile access.\n\n"
            "To start JARVIS with remote mobile access:\n\n```powershell\n.\\start_jarvis.ps1 -TailscaleMobile\n```"
        )
        ok_report = orch._compose_pip_final_report(
            objective="Mobile control panel",
            succeeded=True,
            settings=self.office["settings"],
            tasks=[
                {"title": "[edit] Mobile panel", "mode": "edit", "status": "completed", "result_summary": trailing_out},
                {"title": "[test] CI", "status": "completed", "result_summary": "Ran 6 tests in 1s\n\nOK"},
            ],
        )
        self.assertIn("**How to use it:**", ok_report)
        self.assertIn("-TailscaleMobile", ok_report)

    def test_ephemeral_escalation_puts_all_crew_to_sleep_and_skips_label_outcome(self) -> None:
        runner = FakeRunner(fail_agents={"codex", "qwen"})
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        # Force an ephemeral subagent starter that fails on codex and escalates to permanent gemini!
        bal_quotas = {
            "gemini": {"available": True, "five_hour": {"remaining_percent": 60.0}},
            "codex": {"available": True, "five_hour": {"remaining_percent": 95.0}},
            "claude": {"available": True, "five_hour": {"remaining_percent": 80.0}},
        }
        orch = OfficeOrchestrator(self.store, runner=runner, quota_provider=lambda: bal_quotas)
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix typo in button label", strategy="smart", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"], spawn_as_subagents=True)
        self.assertEqual(res["status"], "completed")
        # Every single permanent critter must be sleeping and zero ephemeral subagents may linger!
        pres = self.store.get_office_presence(oid)
        self.assertTrue(all(not p.get("profile", {}).get("is_ephemeral") for p in pres))
        self.assertTrue(all(p["state"] == "sleeping" for p in pres))

        # Outcome must never pick a bare label like "Manual check:"
        rep = orch._compose_pip_final_report(
            objective="Test outcome",
            succeeded=True,
            settings=self.office["settings"],
            tasks=[
                {"title": "[edit] Fix", "mode": "edit", "status": "completed", "result_summary": "## What changed\n- Fixed routing."},
                {"title": "[review] Fix", "status": "completed", "result_summary": "APPROVED\n\nManual check:\n- Run live Chrome check."},
            ],
        )
        self.assertNotIn("**Outcome:** Manual check:", rep)

    def test_execute_run_auto_commits_and_pushes_verified_edits_to_remote(self) -> None:
        import subprocess
        from critter_hq.runners.cli_runner import RunResult

        bare = Path(self.tmp.name) / "bare_origin.git"
        subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
        ws = Path(self.office["workspace_path"])
        subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@critterhq.local"], cwd=ws, check=True)
        subprocess.run(["git", "config", "user.name", "Critter Test"], cwd=ws, check=True)
        subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=ws, check=True)
        subprocess.run(["git", "add", "."], cwd=ws, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=ws, check=True, capture_output=True)

        class _EditingRunner(FakeRunner):
            def execute(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs["mode"] == "edit":
                    (Path(kwargs["cwd"]) / "app.py").write_text(
                        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
                    )
                    return RunResult(
                        ok=True, agent=kwargs["agent"], model="fake", effort="low",
                        exit_code=0, duration_s=0.1,
                        output="## What changed\n- Updated add() implementation.\n\n## How to use\n1. Call add(1, 2).",
                    )
                if "[review]" in kwargs["prompt"] or "STAGE 5" in kwargs["prompt"]:
                    return RunResult(
                        ok=True, agent=kwargs["agent"], model="fake", effort="low",
                        exit_code=0, duration_s=0.1, output="APPROVED\n- Verified cleanly.",
                    )
                return super().execute(**kwargs)

        orch = OfficeOrchestrator(self.store, runner=_EditingRunner())
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Update add helper", strategy="smart", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")

        # Verify commit was pushed to origin and Pip's final report mentions GitHub
        log_p = subprocess.run(
            ["git", "--git-dir", str(bare), "log", "main", "--oneline", "-n", "1"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn(run["run_id"], log_p.stdout)
        msgs = self.store.list_messages(oid)
        final_msg = next(m for m in msgs if m.get("run_id") == run["run_id"] and m["msg_type"] == "final_report")
        self.assertIn("**GitHub:**", final_msg["body"])
        self.assertIn("pushed to GitHub", final_msg["body"])

    def test_pip_report_skips_cascade_block_and_preserves_worker_notes(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        report = orch._compose_pip_final_report(
            objective="give me the full command to generate the R2 URL and how to update the secret",
            succeeded=False,
            settings=self.office["settings"],
            tasks=[
                {
                    "title": "[edit] give me the command",
                    "mode": "edit",
                    "status": "failed",
                    "error_message": (
                        "Previous editor finished without modifying any files on disk. "
                        "Their notes are unverified and may help locate the issue:\n"
                        "gh secret set SWCOMPAT_INSTALLER_URL --repo ABCPeter123/Mac-Compatible-Solidworks"
                    ),
                },
                {
                    "title": "[test] Automated verification [0-tok CI]",
                    "mode": "read-only",
                    "status": "failed",
                    "error_message": "Blocked because upstream dependency failed.",
                },
            ],
        )
        self.assertNotIn("Blocked because upstream dependency failed", report)
        self.assertIn("SWCOMPAT_INSTALLER_URL", report)
        self.assertIn("Automated checks skipped", report)

        # Markdown report links (.md) must be preserved instead of turned into "the implementation"
        md_report = orch._compose_pip_final_report(
            objective="research omlx and splash",
            succeeded=True,
            settings=self.office["settings"],
            tasks=[
                {
                    "title": "[edit] research",
                    "mode": "edit",
                    "status": "completed",
                    "result_summary": (
                        "Added [RUNTIME_EVALUATION_OMLX_SPLASH.md](file:///E:/workspace/critter-hq/RUNTIME_EVALUATION_OMLX_SPLASH.md) "
                        "documenting the evaluation.\n\n## What changed\n"
                        "- Added a report at [RUNTIME_EVALUATION_OMLX_SPLASH.md](file:///E:/workspace/critter-hq/RUNTIME_EVALUATION_OMLX_SPLASH.md)."
                    ),
                },
            ],
        )
        self.assertIn("RUNTIME_EVALUATION_OMLX_SPLASH.md", md_report)
        self.assertNotIn("the implementation", md_report)

    def test_smart_strategy_routes_pure_qa_to_readonly_even_in_edit_mode(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        oid = self.office["office_id"]
        _, t_qa = orch.plan_tasks(
            office_id=oid,
            objective="how do i run the commands again",
            strategy="smart",
            mode="edit",
        )
        self.assertEqual(len(t_qa), 1)
        self.assertEqual(t_qa[0]["mode"], "read-only")
        self.assertTrue(t_qa[0]["assigned_agent"].startswith(("gemini|", "codex|")))
        self.assertTrue(t_qa[0]["assigned_agent"].endswith("|medium"))

        _, t_edit = orch.plan_tasks(
            office_id=oid,
            objective="Add a dark mode toggle switch in settings and persist the theme preference",
            strategy="smart",
            mode="edit",
        )
        self.assertIn("do NOT skip requested items", t_edit[0]["prompt"])
        self.assertIn("NO TOOLS AVAILABLE", t_edit[2]["prompt"])

    def test_review_edge_case_finding_triggers_auto_repair_instead_of_dead_end_snag(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        from critter_hq.orchestrator.engine import _actionable_code_finding
        bolt_review = (
            "CHANGES_REQUIRED:\n"
            "- “How do I get from home to work?” is classified as chat, but `_run_single` still calls `direct_maps_route` unconditionally.\n"
            "- The new standalone directions parser accepts a destination containing a second action. Add a multi-step guard and regression cases for both issues."
        )
        self.assertTrue(_actionable_code_finding(bolt_review))

        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        _, tasks = orch.plan_tasks(office_id=oid, objective="Fix maps routing", strategy="smart", mode="edit")
        rev_task = next(t for t in tasks if t["title"].startswith("[review]"))
        def _res(out, agent="codex"):
            return RunResult(True, agent, "fake", "medium", 0, 0.01, out)
        with mock.patch.object(
            orch,
            "_dispatch_once",
            side_effect=[_res(bolt_review, "codex"), _res("Fixed both parser guards and added 2 tests.", "gemini"), _res("APPROVED\nBoth edge cases are fixed.", "codex")],
        ) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.run_deterministic_test_stage",
                        return_value={"ok": True, "command": "unittest", "output": "Ran 52 tests in 1s\n\nOK", "duration_s": 1.0}), \
             mock.patch("critter_hq.orchestrator.engine.get_git_diff_summary",
                        return_value={"changed_files": ["app.py"], "diff": "+guard"}):
            ok = orch._run_single_task(
                office_id=oid, workspace=self.ws, task=rev_task, presence_id="codex",
                is_ephemeral=False, by_id={t["task_id"]: t for t in tasks}, settings=self.office["settings"],
                effort_override=None, allow_high_cost=False, timeout_s=10, run_context={"objective": "Fix maps routing"},
            )
        self.assertTrue(ok)
        self.assertEqual([c.kwargs["mode"] for c in dispatch.call_args_list], ["read-only", "edit", "read-only"])
        self.assertEqual(dispatch.call_args_list[1].kwargs["eff_name"], "medium")

    def test_prompt_enhancer_translates_casual_prompt_and_respects_toggle(self) -> None:
        from critter_hq.orchestrator.engine import _should_enhance_prompt
        self.assertTrue(_should_enhance_prompt("continue working on solidworks", [{"mode": "edit"}]))
        self.assertFalse(_should_enhance_prompt("how do i run jarvis?", [{"mode": "read-only"}]))
        long_structured = "Continue building on commit c3c299b.\n1. Build live simulator.\n2. Expand dataset.\n" + ("x" * 400)
        self.assertFalse(_should_enhance_prompt(long_structured, [{"mode": "edit"}]))

        class EnhancerRunner(FakeRunner):
            enable_prompt_enhancer = True

            def execute(self, **kwargs):
                res = super().execute(**kwargs)
                if "STAGE [enhance]" in str(kwargs.get("prompt") or ""):
                    res.output = (
                        "1. Check out the active Stage 10 branch and avoid doc-only edits on main.\n"
                        "2. Run the live check via gh CLI and fix the concrete UI occlusion bug.\n"
                        "3. Run automated tests and report exact verification commands."
                    )
                return res

        runner = EnhancerRunner()
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="continue working on solidworks", strategy="smart", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertTrue(any("STAGE [enhance]" in str(c["prompt"]) for c in runner.calls))
        edit_call = next(c for c in runner.calls if c["mode"] == "edit")
        self.assertIn("ENHANCED ENGINEERING DIRECTIVE", str(edit_call["prompt"]))
        self.assertIn("Check out the active Stage 10 branch", str(edit_call["prompt"]))
        msgs = self.store.list_messages(oid, limit=25)
        self.assertTrue(any("Enhanced Directive" in (m.get("body") or "") for m in msgs))

        # When toggled OFF in Pip tuning, enhancer does not run
        self.store.update_office_settings(oid, {"tuning": {"enhance_prompts": False}})
        runner2 = EnhancerRunner()
        orch2 = OfficeOrchestrator(self.store, runner=runner2)
        run2, _ = orch2.plan_tasks(office_id=oid, objective="continue working on solidworks", strategy="smart", mode="edit")
        res2 = orch2.execute_run(office_id=oid, run_id=run2["run_id"])
        self.assertEqual(res2["status"], "completed")
        self.assertFalse(any("STAGE [enhance]" in str(c["prompt"]) for c in runner2.calls))

    def test_usage_block_never_leaves_unclosed_code_fence(self) -> None:
        orch = OfficeOrchestrator(self.store, runner=FakeRunner())
        ed_out = (
            "## What changed\n- Added prompt simulator.\n\n"
            "## How to use\nRun:\n```powershell\npython sim.py\n```\n"
            + ("More details about simulator options and flags.\n" * 35)
            + "```powershell\npython sim.py --all\n```\n"
        )
        rep = orch._compose_pip_final_report(
            objective="Simulator", succeeded=True, settings={},
            tasks=[{"title": "[edit] Sim", "mode": "edit", "status": "completed", "result_summary": ed_out}],
        )
        self.assertEqual(rep.count("```") % 2, 0)

    def test_edit_verifying_preexisting_uncommitted_changes_does_not_snag(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        orch = OfficeOrchestrator(self.store, runner=HeadlessCLIRunner())
        oid = self.office["office_id"]
        _, tasks = orch.plan_tasks(office_id=oid, objective="continue, you were cutoff", strategy="smart", mode="edit")
        ed_task = next(t for t in tasks if t["title"].startswith("[edit]"))
        verified_out = (
            "## What changed\n- No files were changed in this continuation; existing uncommitted changes remain ready.\n\n"
            "## Verification\n- 232/232 passed (100%). All 50 tests ran and passed.\n"
        )
        with mock.patch.object(orch, "_dispatch_once", return_value=RunResult(True, "gemini", "gemini-4-hydrogen", "medium", 0, 1.0, verified_out)) as dispatch, \
             mock.patch("critter_hq.orchestrator.engine.snapshot_worktree", return_value="dirty-unchanged"):
            ok = orch._run_single_task(
                office_id=oid, workspace=self.ws, task=ed_task, presence_id="gemini",
                is_ephemeral=False, by_id={t["task_id"]: t for t in tasks}, settings=self.office["settings"],
                effort_override=None, allow_high_cost=False, timeout_s=10,
                run_context={"objective": "continue, you were cutoff", "initial_dirty_files": {"app.py": "abc123"}},
            )
        self.assertTrue(ok)
        self.assertEqual(dispatch.call_count, 1)

    def test_local_deploy_request_launches_preview_manager_and_reports_live_url(self) -> None:
        from critter_hq.runners.app_preview import AppPreviewManager
        pm = AppPreviewManager(self.root / "previews")
        fake_res = {
            "ok": True, "running": True, "url": "http://127.0.0.1:3141", "port": 3141, "pid": 4242,
            "label": "npm start",
            "qa": {"ok": True, "browser": "chrome.exe", "http_status": 200, "dom_text_len": 850, "issues": []},
        }
        orch = OfficeOrchestrator(self.store, runner=FakeRunner(), preview_manager=pm)
        oid = self.office["office_id"]
        run, tasks = orch.plan_tasks(office_id=oid, objective="for now, make the app deploy locally", strategy="smart", mode="edit")
        self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0]["title"].startswith("[deploy]"))
        with mock.patch.object(pm, "start_preview", return_value=fake_res) as start_mock:
            res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        start_mock.assert_called_once()
        msgs = self.store.list_messages(oid, limit=20)
        final_msg = next(m for m in msgs if m["msg_type"] == "final_report")
        self.assertIn("http://127.0.0.1:3141", final_msg["body"])
        self.assertIn("Visual QA passed", final_msg["body"])


if __name__ == "__main__":
    unittest.main()
