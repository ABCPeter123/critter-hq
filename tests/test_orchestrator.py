"""Tests for Pip the Owl orchestrator: minimal wakeups, DAG chains, file leases, and circuit breaker."""
from __future__ import annotations

import tempfile
import unittest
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
        return RunResult(ok=True, agent=agent, model="fake", effort=effort, exit_code=0, duration_s=0.02, output=f"{agent} completed cleanly.")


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
        pip_msgs = [m["body"] for m in self.store.list_messages(oid, limit=20) if m["sender"] == "Pip"]
        self.assertTrue(any("Hey Mochi" in b and "can you grab this one?" in b for b in pip_msgs))
        self.assertTrue(any("All wrapped up!" in b for b in pip_msgs))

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
        self.assertEqual(len(remaining), 4)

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
        self.assertEqual(len(tasks), 2)
        self.assertTrue(tasks[0]["assigned_agent"].startswith("gemini|"))
        self.assertEqual(tasks[0]["mode"], "read-only")
        self.assertTrue(tasks[1]["assigned_agent"].startswith("qwen|"))
        self.assertEqual(tasks[1]["mode"], "edit")

        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        self.assertEqual([c["agent"] for c in runner.calls], ["gemini", "qwen"])
        self.assertIn("TEAMMATE HANDOFF", str(runner.calls[1]["prompt"]))
        self.assertIn("Apply the exact TARGET -> REPLACEMENT edits", str(runner.calls[1]["prompt"]))

        # When both paid agents are disabled, auto edit falls back cleanly to solo Mochi with preloaded file slices!
        self.store.update_office_settings(oid, {"providers": {"codex": {"enabled": False}, "gemini": {"enabled": False}}})
        run2, tasks2 = orch.plan_tasks(office_id=oid, objective="Fix greet() in app.py", strategy="auto", mode="edit")
        self.assertEqual(len(tasks2), 1)
        self.assertTrue(tasks2[0]["assigned_agent"].startswith("qwen|"))
        res2 = orch.execute_run(office_id=oid, run_id=run2["run_id"])
        self.assertEqual(res2["status"], "completed")
        self.assertIn("PRELOADED FILE SLICES", str(runner.calls[-1]["prompt"]))


if __name__ == "__main__":
    unittest.main()
