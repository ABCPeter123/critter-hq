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
        pip_records = [m for m in self.store.list_messages(oid, limit=20) if m["sender"] == "Pip"]
        self.assertTrue(any("Hey Mochi" in m["body"] and "can you grab this one?" in m["body"] for m in pip_records))
        self.assertTrue(any(m["msg_type"] == "final_report" for m in pip_records))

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
        # Fast Turbo Paid-First Pipeline for default 'auto' edits:
        # Wave 1: [edit] directly on cheapest fast agent (Nova/Gemini) with Tier-0 KG slices
        # Wave 2: [test] orchestrator (0-token fast targeted CI)
        # Wave 3: [review] independent verifier (Bolt/Codex) — keeping scarce Claude in reserve!
        titles = [t["title"] for t in tasks]
        self.assertEqual(len(tasks), 3)
        self.assertTrue(titles[0].startswith("[edit]"))
        self.assertTrue(titles[1].startswith("[test]"))
        self.assertTrue(titles[2].startswith("[review]"))
        edit_prov = tasks[0]["assigned_agent"].split("|")[0]
        rev_prov = tasks[2]["assigned_agent"].split("|")[0]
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
        self.assertEqual(wave1_agents, {"qwen", "gemini", "codex"})

        # Pure questions auto-downgrade to a single fast read-only answer even when UI mode is 'edit'!
        run_q, tasks_q = orch.plan_tasks(
            office_id=oid,
            objective="tell me the commands to run jarvis",
            strategy="auto",
            mode="edit",
        )
        self.assertEqual(len(tasks_q), 1)
        self.assertEqual(tasks_q[0]["mode"], "read-only")
        self.assertTrue(tasks_q[0]["assigned_agent"].startswith("qwen|"))

    def test_5stage_edit_escalates_automatically_when_mochi_fails(self) -> None:
        # Simulate Mochi (qwen) failing — Pip must automatically escalate [search] and [edit] to Tier 2 paid agent!
        runner = FakeRunner(fail_agents={"qwen"})
        orch = OfficeOrchestrator(self.store, runner=runner)
        oid = self.office["office_id"]
        run, _ = orch.plan_tasks(office_id=oid, objective="Fix greet() in app.py", strategy="5-stage", mode="edit")
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")
        # Edit tried qwen first, then escalated automatically to Nova (gemini) before Bolt (codex)!
        edit_agents = [c["agent"] for c in runner.calls if c["mode"] == "edit"]
        self.assertEqual(edit_agents[:2], ["qwen", "gemini"])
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
        # Must include plain-English sections, clean headings, full review output, and NEVER cut off inside "sentence"
        self.assertIn("### The Answer", report)
        self.assertIn("### What Changed", report)
        self.assertIn("### How Things Are Working", report)
        self.assertIn("#### Nova", report)
        self.assertIn("#### Sage", report)
        self.assertIn("APPROVED", report)
        self.assertNotIn("senten…", report)
        self.assertNotIn("sente…", report)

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
        self.assertTrue(tasks[0]["assigned_agent"].endswith("|high"))
        self.assertTrue(tasks[2]["assigned_agent"].endswith("|medium"))
        res = orch.execute_run(office_id=oid, run_id=run["run_id"])
        self.assertEqual(res["status"], "completed")

        # Explicit allow_high_cost=False must cap adaptive effort at 'medium'
        run_cap, tasks_cap = orch.plan_tasks(
            office_id=oid,
            objective="Investigate performance latency bottleneck and refactor the worker pipeline",
            strategy="auto",
            mode="edit",
            allow_high_cost=False,
        )
        self.assertTrue(tasks_cap[0]["assigned_agent"].endswith("|medium"))
        res_cap = orch.execute_run(office_id=oid, run_id=run_cap["run_id"], allow_high_cost=False)
        self.assertEqual(res_cap["status"], "completed")

    def test_runtime_quota_429_triggers_cooldown_and_auto_reroute(self) -> None:
        from critter_hq.runners.cli_runner import RunResult

        class _QuotaFailRunner(FakeRunner):
            def execute(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs["agent"] == "gemini":
                    return RunResult(
                        ok=False, agent="gemini", model=kwargs.get("model") or "gemini-4-hydrogen",
                        effort=kwargs.get("effort") or "low", exit_code=1, duration_s=0.1,
                        output="", stderr_tail="HTTP 429: You hit your usage limit. Resets in 3h.",
                    )
                return RunResult(
                    ok=True, agent=kwargs["agent"], model=kwargs.get("model") or "local-agent",
                    effort=kwargs.get("effort") or "local", exit_code=0, duration_s=0.1,
                    output="APPROVED\nRerouted cleanly.",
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

        # Bug-diagnosis read-only questions route to Nova (low) instead of 4B Mochi
        _, diag_tasks = orch.plan_tasks(
            office_id=oid,
            objective="The UI is mismatched in the floor plan where agents are not aligned, please check.",
            strategy="auto",
            mode="edit",
        )
        self.assertEqual(diag_tasks[0]["mode"], "read-only")
        self.assertTrue(diag_tasks[0]["assigned_agent"].startswith("gemini|"))
        self.assertTrue(diag_tasks[0]["assigned_agent"].endswith("|low"))


if __name__ == "__main__":
    unittest.main()
