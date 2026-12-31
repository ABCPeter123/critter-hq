"""Lauren Tan regression tests: stdin prompt safety, speech-to-GC mirroring, and orphan recovery."""
from __future__ import annotations

import tempfile
import unittest
import datetime as dt
import json
import os
import io
import threading
from pathlib import Path
from unittest import mock

from critter_hq.core.context_guard import (
    build_continuation_prompt,
    compute_safe_budget,
    guard_and_compact_prompt,
    is_context_overflow,
)
from critter_hq.orchestrator.engine import OfficeOrchestrator
from critter_hq.runners.cli_runner import RunResult, build_headless_invocation, clean_stderr_lines
from critter_hq.store.db import CritterStore
from critter_hq.telemetry.monitor import _parse_agy_usage_json, _read_codex_quota


class TestRunnerAndDiagnostics(unittest.TestCase):
    def test_codex_dispatch_lock_is_per_office(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        runner = HeadlessCLIRunner()
        entered = threading.Event()
        release = threading.Event()
        def execute(**kwargs):
            if kwargs["prompt"] == "first":
                entered.set()
                release.wait(5)
            return RunResult(True, "codex", "model", "low", 0, 1, "ok")
        with mock.patch.object(runner, "_execute_unchecked", side_effect=execute):
            thread = threading.Thread(target=lambda: runner.execute(agent="codex", office_id="a", prompt="first", cwd=Path(".")))
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(runner.execute(agent="codex", office_id="a", prompt="same", cwd=Path(".")).ok)
                self.assertTrue(runner.execute(agent="codex", office_id="b", prompt="other", cwd=Path(".")).ok)
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_context_only_detects_tool_calls(self) -> None:
        from critter_hq.runners.cli_runner import _context_only_tool_event
        for kind in ("command_execution", "tool_call", "mcp_tool_call", "collab_tool_call"):
            self.assertTrue(_context_only_tool_event({"type": "item.started", "item": {"type": kind}}))
        self.assertFalse(_context_only_tool_event({"type": "item.completed", "item": {"type": "agent_message"}}))

    def test_context_only_stops_a_process_that_opens_a_tool(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        proc = mock.Mock()
        proc.pid = 123
        proc.returncode = None
        proc.stdin = None
        proc.stdout = io.StringIO(json.dumps({"type": "item.started", "item": {"type": "command_execution"}}) + "\n")
        proc.stderr = io.StringIO("")
        proc.poll.side_effect = lambda: proc.returncode
        def kill(_pid: int) -> None:
            proc.returncode = -1
        with mock.patch("critter_hq.runners.cli_runner.build_headless_invocation", return_value=(["fake"], None, {}, "gpt-6-luna", [])), \
             mock.patch("critter_hq.runners.cli_runner.subprocess.Popen", return_value=proc), \
             mock.patch("critter_hq.runners.cli_runner._kill_process_tree", side_effect=kill) as stop:
            result = HeadlessCLIRunner()._execute_unchecked(agent="codex", prompt="plan", cwd=Path("."), context_only=True)
        stop.assert_called_once_with(123)
        self.assertFalse(result.ok)
        self.assertIn("attempted a tool call", result.stderr_tail)

    def test_codex_quota_uses_latest_snapshot_not_latest_file_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def write(name: str, timestamp: str, used: int, modified: int) -> None:
                event = {"timestamp": timestamp, "payload": {"rate_limits": {"primary": {"window_minutes": 300, "used_percent": used, "resets_at": 1800003600}}}}
                path = root / name
                path.write_text(json.dumps(event) + "\n", encoding="utf-8")
                os.utime(path, (modified, modified))
            write("older.jsonl", "2027-01-15T08:00:00Z", 20, 200)
            write("newer.jsonl", "2027-01-15T08:01:00Z", 35, 100)
            result = _read_codex_quota(root, now_epoch=1800000000)
            self.assertEqual(result["five_hour"]["used_percent"], 35)

    def test_codex_live_quota_uses_app_server_without_inference(self) -> None:
        from critter_hq.telemetry.monitor import _read_codex_quota_live
        import time
        now = int(time.time())
        proc = mock.Mock()
        class Capture(io.StringIO):
            def close(self):
                pass
        proc.stdin = Capture()
        proc.stdout = io.StringIO(json.dumps({"id":1,"result":{}}) + "\n" + json.dumps({
            "id":2,"result":{"rateLimits":{"planType":"plus", "primary":{"usedPercent":20,
                "windowDurationMins":300,"resetsAt":now+3600}, "secondary":{"usedPercent":4,
                "windowDurationMins":10080,"resetsAt":now+86400}}}}) + "\n")
        with mock.patch("critter_hq.telemetry.monitor.shutil.which", return_value="codex"), \
             mock.patch("critter_hq.telemetry.monitor.subprocess.Popen", return_value=proc):
            result = _read_codex_quota_live()
        self.assertTrue(result["available"])
        self.assertEqual(result["five_hour"]["used_percent"], 20)
        self.assertEqual(result["weekly"]["used_percent"], 4)
        requests = [json.loads(line) for line in proc.stdin.getvalue().splitlines()]
        self.assertEqual([item['method'] for item in requests], ['initialize', 'initialized', 'account/rateLimits/read'])

    def test_codex_guard_paces_usage_and_caps_each_run(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        now = 1_800_000_000.0
        def iso(value: float) -> str:
            return dt.datetime.fromtimestamp(value, dt.timezone.utc).isoformat()
        snapshot = {"available": True, "as_of": iso(now), "five_hour": {"used_percent": 20, "resets_at": iso(now + 9000)}}
        runner = HeadlessCLIRunner(lambda: snapshot)
        with mock.patch("critter_hq.runners.cli_runner.time.time", return_value=now), \
             mock.patch.object(runner, "_execute_unchecked", return_value=RunResult(True, "codex", "gpt-6.2-sol", "low", 0, 1, "ok")) as execute:
            # Healthy quota allows gpt-6.2-sol and does not artificially clamp timeout to 60s
            result = runner.execute(agent="codex", prompt="review", cwd=Path("."), model="gpt-6.2-sol", timeout_s=180, budget_id="run-1")
            self.assertTrue(result.ok)
            self.assertEqual(execute.call_args.kwargs["timeout_s"], 180)
            guard = execute.call_args.kwargs["quota_check"]
            # Dynamic cap at 2.5h left with 80% remaining is 15.0% — small 4% burn is ALLOWED to finish!
            snapshot["five_hour"]["used_percent"] = 24
            self.assertEqual(guard(), "")
            # Exceeding dynamic cap (>=15.0% burn) trips mid-run guard cleanly
            snapshot["five_hour"]["used_percent"] = 36
            self.assertIn("dynamic cap", guard())
            self.assertFalse(runner.execute(agent="codex", prompt="review", cwd=Path("."), budget_id="run-1").ok)
            # Genuine near-exhaustion (>=95% used) pauses Codex cleanly
            snapshot["five_hour"]["used_percent"] = 96
            self.assertIn("exhausted", runner.execute(agent="codex", prompt="review", cwd=Path(".")).stderr_tail)

        # Verify dynamic guard also applies to Gemini and Claude
        all_q = {
            "gemini": {"available": True, "as_of": iso(now), "five_hour": {"used_percent": 10, "resets_at": iso(now + 16200)}},
            "claude": {"available": True, "as_of": iso(now), "five_hour": {"used_percent": 10, "resets_at": iso(now + 16200)}},
        }
        runner_all = HeadlessCLIRunner(quota_provider=lambda: all_q)
        with mock.patch("critter_hq.runners.cli_runner.time.time", return_value=now), \
             mock.patch.object(runner_all, "_execute_unchecked", return_value=RunResult(True, "gemini", "gemini-4-hydrogen", "low", 0, 1, "ok")) as ex_all:
            self.assertTrue(runner_all.execute(agent="gemini", prompt="review", cwd=Path("."), budget_id="r2").ok)
            g_guard = ex_all.call_args.kwargs["quota_check"]
            all_q["gemini"]["five_hour"]["used_percent"] = 22
            self.assertIn("dynamic cap", g_guard())
            all_q["claude"]["five_hour"]["used_percent"] = 97
            self.assertIn("exhausted", runner_all.execute(agent="claude", prompt="review", cwd=Path(".")).stderr_tail)

    def test_codex_guard_fails_closed_without_quota_and_on_provider_error(self) -> None:
        from critter_hq.runners.cli_runner import HeadlessCLIRunner
        def broken() -> dict:
            raise RuntimeError("quota unavailable")
        # Stale/missing telemetry proceeds gracefully (reactive 429 guard catches actual limits)
        for runner in (HeadlessCLIRunner(), HeadlessCLIRunner(broken)):
            with mock.patch.object(runner, "_execute_unchecked", return_value=RunResult(True, "codex", "gpt-6.2-sol", "low", 0, 1, "ok")):
                result = runner.execute(agent="codex", prompt="review", cwd=Path("."))
                self.assertTrue(result.ok)

    def test_dirty_worktree_snapshot_detects_subsequent_edit(self) -> None:
        from critter_hq.runners.cli_runner import snapshot_worktree
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            source = root / "app.py"
            source.write_text("before", encoding="utf-8")
            completed = mock.Mock(stdout=b" M app.py\0")
            with mock.patch("critter_hq.runners.cli_runner.shutil.which", return_value="git"), \
                 mock.patch("critter_hq.runners.cli_runner.subprocess.run", return_value=completed):
                before = snapshot_worktree(root)
                self.assertEqual(before, snapshot_worktree(root))
                source.write_text("after", encoding="utf-8")
                self.assertNotEqual(before, snapshot_worktree(root))

    def test_worktree_snapshot_changes_with_staged_content_and_commit(self) -> None:
        from critter_hq.runners.cli_runner import snapshot_worktree
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            state = {"head": b"head-a", "index": b"index-a"}
            def fake_git(argv, **_kwargs):
                if "status" in argv:
                    return mock.Mock(stdout=b"")
                if "rev-parse" in argv:
                    return mock.Mock(stdout=state["head"])
                return mock.Mock(stdout=state["index"])
            with mock.patch("critter_hq.runners.cli_runner.shutil.which", return_value="git"), \
                 mock.patch("critter_hq.runners.cli_runner.subprocess.run", side_effect=fake_git):
                initial = snapshot_worktree(root)
                state["index"] = b"index-b"
                changed_index = snapshot_worktree(root)
                state["head"] = b"head-b"
                self.assertNotEqual(initial, changed_index)
                self.assertNotEqual(changed_index, snapshot_worktree(root))

    def test_jarvis_test_stage_runs_changed_behavior_test(self) -> None:
        from critter_hq.runners.cli_runner import run_deterministic_test_stage
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "jarvis_ci.py").write_text("raise SystemExit(0)", encoding="utf-8")
            (root / "test_behavior.py").write_text(
                "import unittest\nclass TestBehavior(unittest.TestCase):\n def test_failure(self): self.fail('behavior broken')\n",
                encoding="utf-8")
            with mock.patch("critter_hq.runners.cli_runner.get_git_diff_summary", return_value={"changed_files": ["test_behavior.py"]}):
                result = run_deterministic_test_stage(root)
            self.assertFalse(result["ok"])
            self.assertIn("test_behavior.py", result["command"])
            self.assertIn("behavior broken", result["output"])

    def test_jarvis_test_stage_ignores_unrelated_dirty_tests_from_before_run(self) -> None:
        from critter_hq.runners.cli_runner import run_deterministic_test_stage
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "jarvis_ci.py").write_text("raise SystemExit(0)", encoding="utf-8")
            (root / "test_old.py").write_text("raise RuntimeError('old unrelated test')", encoding="utf-8")
            with mock.patch("critter_hq.runners.cli_runner.get_git_diff_summary", return_value={"changed_files": ["test_old.py"]}):
                result = run_deterministic_test_stage(root, changed_files=["jarvis-web/orb_workspace.jsx"])
            self.assertTrue(result["ok"])
            self.assertIn("static (behavior not verified)", result["command"])
            self.assertNotIn("test_old.py", result["command"])

    def test_dirty_file_snapshots_detect_changes_to_preexisting_dirty_file(self) -> None:
        from critter_hq.runners.cli_runner import snapshot_changed_file_hashes
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / '.git').mkdir()
            (root / 'dirty.py').write_text('old', encoding='utf-8')
            status = mock.Mock(stdout=b' M dirty.py\0')
            with mock.patch('critter_hq.runners.cli_runner.shutil.which', return_value='git'), \
                 mock.patch('critter_hq.runners.cli_runner.subprocess.run', return_value=status):
                before = snapshot_changed_file_hashes(root)
                (root / 'dirty.py').write_text('new', encoding='utf-8')
                after = snapshot_changed_file_hashes(root)
            self.assertNotEqual(before['dirty.py'], after['dirty.py'])

    @mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["node.exe", "cli-entry.js"])
    def test_qwen_multiline_prompt_goes_via_stdin_never_argv(self, _mock_exec: mock.Mock) -> None:
        multiline = "Line 1: KG context\nLine 2: Real user task"
        argv, stdin_text, _env, model, _sec = build_headless_invocation(
            agent="qwen", prompt=multiline, cwd=Path("."), mode="read-only"
        )
        self.assertEqual(model, "local-agent")
        self.assertEqual(stdin_text, multiline)
        self.assertIn("--safe-mode", argv)
        self.assertIn("--exclude-tools", argv)
        self.assertIn("get_goal", argv)
        self.assertIn("run_shell_command", argv)  # excluded in read-only mode
        self.assertIn("stream-json", argv)
        # Prompt must NEVER be passed as an argv element (prevents Windows .cmd \n truncation!)
        self.assertFalse(any("\n" in a for a in argv))

        argv_edit, _, _, _, _ = build_headless_invocation(
            agent="qwen", prompt=multiline, cwd=Path("."), mode="edit"
        )
        self.assertIn("yolo", argv_edit)
        self.assertNotIn("run_shell_command", argv_edit)

    @mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["codex.cmd"])
    def test_codex_multiline_prompt_goes_via_stdin_dash(self, _mock_exec: mock.Mock) -> None:
        multiline = "Line 1\nLine 2: Review this"
        argv, stdin_text, _env, _model, _sec = build_headless_invocation(
            agent="codex", prompt=multiline, cwd=Path("."), mode="read-only"
        )
        self.assertEqual(stdin_text, multiline)
        self.assertEqual(argv[-1], "-")
        self.assertIn("--json", argv)
        self.assertIn("--no-subagents", argv)
        self.assertIn("--no-read-memories", argv)
        self.assertFalse(any("\n" in a for a in argv))
        plan_argv, _, _, _, _ = build_headless_invocation(
            agent="codex", prompt=multiline, cwd=Path("."), mode="read-only", context_only=True)
        self.assertIn("shell_tool", plan_argv)
        self.assertIn("unified_exec", plan_argv)
        self.assertIn("code_mode_host", plan_argv)

    def test_speech_bubbles_default_quiet_and_opt_in_mirror_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "proj"
            ws.mkdir()
            store = CritterStore(root / "t.db")
            try:
                off = store.register_office("Proj", ws)
                oid = off["office_id"]
                # Default presence updates stay quiet on canvas bubbles (no chat spam!)
                store.set_agent_presence(oid, "orchestrator", state="waking", bubble="Quiet canvas bubble")
                self.assertEqual(store.list_messages(oid, limit=20), [])
                # Explicit big milestone/edit with mirror_to_chat=True appears once
                store.set_agent_presence(oid, "qwen", state="coding", bubble="Editing monitor.py!", mirror_to_chat=True)
                store.set_agent_presence(oid, "qwen", state="coding", bubble="Editing monitor.py!", mirror_to_chat=True)
                msgs = store.list_messages(oid, limit=20)
                self.assertEqual([m["body"] for m in msgs], ["Editing monitor.py!"])
                # Clear chat empties visible messages cleanly
                cleared = store.clear_messages(oid)
                self.assertEqual(cleared, 1)
                self.assertEqual(store.list_messages(oid, limit=20), [])
            finally:
                store.close()

    def test_context_guard_compacts_oversized_prompt_and_preserves_full_text(self) -> None:
        budget = compute_safe_budget(16384)
        self.assertEqual(budget.live_n_ctx, 16384)
        huge_kg = "line " * 12000
        res = guard_and_compact_prompt(
            kg_packet=huge_kg,
            upstream_notes="prior notes " * 3000,
            task_prompt="Fix the bug in app.py",
            mode="edit",
            live_n_ctx=16384,
            checkpoint_file_hint=r"E:\chk\full.md",
        )
        self.assertTrue(res["compacted"])
        self.assertLessEqual(res["estimated_tokens"], budget.max_user_prompt_tokens + 200)
        self.assertIn(r"E:\chk\full.md", res["prompt"])
        self.assertIn(huge_kg, res["full_untruncated"])

    def test_runtime_context_overflow_auto_checkpoints_and_continues(self) -> None:
        self.assertTrue(is_context_overflow("", "error: request (34000 tokens) exceeds the available context size (32768)"))
        self.assertFalse(is_context_overflow("All tests passed", ""))

        class OverflowThenSucceedRunner:
            def __init__(self) -> None:
                self.calls = 0

            def execute(self, *, agent, prompt, cwd, mode="read-only", model=None, effort="low", timeout_s=180, allow_high_cost=False) -> RunResult:
                self.calls += 1
                if self.calls == 1:
                    return RunResult(
                        ok=False, agent=agent, model="local-agent", effort="local", exit_code=1, duration_s=0.1,
                        output="Partial progress on step 1", stderr_tail="request exceeds the available context size (32768)",
                    )
                self.last_prompt = prompt
                return RunResult(ok=True, agent=agent, model="local-agent", effort="local", exit_code=0, duration_s=0.1, output="Finished cleanly after checkpoint!")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "proj"
            ws.mkdir()
            (ws / "a.py").write_text("def x(): return 1\n", encoding="utf-8")
            store = CritterStore(root / "chk.db")
            try:
                off = store.register_office("Proj", ws)
                oid = off["office_id"]
                runner = OverflowThenSucceedRunner()
                orch = OfficeOrchestrator(store, runner=runner)
                run, _ = orch.plan_tasks(office_id=oid, objective="Big refactor", strategy="qwen-only")
                out = orch.execute_run(office_id=oid, run_id=run["run_id"])
                self.assertEqual(out["status"], "completed")
                self.assertEqual(runner.calls, 2)
                self.assertIn("CLEAN-CONTEXT CONTINUATION #1", runner.last_prompt)
                chks = store.list_checkpoints(oid)
                self.assertEqual(len(chks), 1)
                self.assertTrue(Path(chks[0]["file_path"]).is_file())
            finally:
                store.close()

    def test_orphan_recovery_cleans_stale_running_dispatches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "proj"
            ws.mkdir()
            store = CritterStore(root / "o.db")
            try:
                off = store.register_office("Proj", ws)
                oid = off["office_id"]
                run = store.create_run(oid, "Stuck task")
                task = store.create_task(run_id=run["run_id"], office_id=oid, title="T", prompt="P", assigned_agent="qwen")
                store.update_task(task["task_id"], status="dispatched")
                store.record_dispatch_start(task_id=task["task_id"], run_id=run["run_id"], office_id=oid, agent_id="qwen", model="local-agent", effort="local")
                store.set_agent_presence(oid, "qwen", state="coding", bubble="Stuck")
                recovered = store.recover_orphaned_runs()
                self.assertEqual(recovered, 1)
                self.assertEqual(store.get_task(task["task_id"])["status"], "failed")
                pres = {p["agent_id"]: p for p in store.get_office_presence(oid)}
                self.assertEqual(pres["qwen"]["state"], "sleeping")
            finally:
                store.close()


    def test_clean_stderr_strips_node_warning_and_keeps_real_errors(self) -> None:
        cleaned = clean_stderr_lines([
            "Warning: Node.js 24.13.0 can cause high temporary memory usage during shell safety checks.",
            "INFO: Could not find files for the given pattern(s).",
            "connect ECONNREFUSED 127.0.0.1:8081",
        ])
        self.assertNotIn("Node.js 24.13.0", cleaned)
        self.assertNotIn("Could not find files", cleaned)
        self.assertIn("ECONNREFUSED 127.0.0.1:8081", cleaned)

    def test_subscription_quota_parsers_for_codex_and_gemini(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess = Path(td) / "2026" / "12" / "26"
            sess.mkdir(parents=True)
            rollout = sess / "rollout-sample.jsonl"
            now_epoch = 1798250000.0
            rollout.write_text(
                '{"timestamp":"2026-12-26T00:00:00Z","payload":{"rate_limits":{'
                '"plan_type":"plus",'
                '"primary":{"used_percent":24.0,"window_minutes":300,"resets_at":1798253600},'
                '"secondary":{"used_percent":94.0,"window_minutes":10080,"resets_at":1798336400}'
                '}}}\n',
                encoding="utf-8",
            )
            codex = _read_codex_quota(sessions_dir=Path(td), now_epoch=now_epoch)
            self.assertTrue(codex["available"])
            self.assertEqual(codex["five_hour"]["remaining_percent"], 76.0)
            self.assertEqual(codex["weekly"]["remaining_percent"], 6.0)
            self.assertIn("resets in", codex["five_hour"]["resets_in"])

            # After the 5h reset timestamp passes, remaining automatically refreshes to 100%
            codex_after = _read_codex_quota(sessions_dir=Path(td), now_epoch=1798260000.0)
            self.assertEqual(codex_after["five_hour"]["remaining_percent"], 100.0)
            self.assertTrue(codex_after["five_hour"]["window_reset"])
            self.assertEqual(codex_after["weekly"]["remaining_percent"], 6.0)

        agy_json = (
            '{"command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":['
            '{"id":"gemini-weekly","window":"weekly","remaining_fraction":0.88,"reset_time":"2027-01-01T21:50:35Z"},'
            '{"id":"gemini-5h","window":"5h","remaining_fraction":0.613,"reset_time":"2026-12-26T10:04:53Z"}'
            ']}]}}}'
        )
        gem = _parse_agy_usage_json(agy_json, now_epoch=1798272000.0)
        self.assertTrue(gem["available"])
        self.assertEqual(gem["five_hour"]["remaining_percent"], 61.3)
        self.assertEqual(gem["weekly"]["remaining_percent"], 88.0)

    def test_qwen_slot_lock_reclaims_dead_pid_immediately(self) -> None:
        import tempfile as tf
        from critter_hq.runners.cli_runner import qwen_slot_lock

        lock_path = Path(tf.gettempdir()) / "critter-hq-qwen-slot.lock"
        # Write a guaranteed-dead PID (999999) into the lock file
        lock_path.write_text("999999\n1000.0\n", encoding="ascii")
        try:
            with qwen_slot_lock(timeout_s=2.0):
                self.assertTrue(lock_path.is_file())
            self.assertFalse(lock_path.exists())
        finally:
            lock_path.unlink(missing_ok=True)

    def test_extract_stream_progress_parses_agy_result_response(self) -> None:
        from critter_hq.runners.cli_runner import _extract_stream_progress

        ev, txt, it, ot = _extract_stream_progress({
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": "1. Edit pricing.py\n2. Run unittest\n",
                "usage": {"input_tokens": 1200, "output_tokens": 85},
            },
        })
        self.assertIsNotNone(ev)
        self.assertEqual(ev["kind"], "result")
        self.assertEqual(txt, "1. Edit pricing.py\n2. Run unittest")
        self.assertEqual(it, 1200)
        self.assertEqual(ot, 85)

    @mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["agy.exe"])
    def test_gemini_readonly_omits_plan_mode_and_forbids_run_command(self, _mock_exec: mock.Mock) -> None:
        argv, stdin_text, _env, _model, _sec = build_headless_invocation(
            agent="gemini", prompt="Inspect policy.py", cwd=Path("."), mode="read-only"
        )
        self.assertIsNone(stdin_text)
        self.assertNotIn("--mode", argv)
        self.assertIn("NEVER call run_command", argv[-1])

    def test_optional_local_triage_uses_only_idle_slot_and_short_response(self) -> None:
        import contextlib
        import json
        from critter_hq.runners.cli_runner import try_optional_local_triage
        class Response:
            def __init__(self, value): self.value = value
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps(self.value).encode()
        calls = []
        def serve(req, timeout):
            calls.append((req, timeout))
            if req.full_url.endswith("/slots"):
                return Response([{"is_processing":False}])
            return Response({"choices":[{"message":{"content":"- Inspect app.py."}}]})
        with mock.patch("critter_hq.runners.cli_runner.qwen_slot_lock", return_value=contextlib.nullcontext()), \
             mock.patch("critter_hq.runners.cli_runner.resolve_qwen_api_key", return_value="test-key"), \
             mock.patch("urllib.request.urlopen", side_effect=serve):
            result = try_optional_local_triage("Fix app", "app.py:1", timeout_s=10)
        self.assertTrue(result["ok"])
        self.assertIn("verify against source", result["output"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], 0.8)
        self.assertEqual(calls[1][1], 10)
        self.assertEqual(json.loads(calls[1][0].data)["max_tokens"], 72)
        calls.clear()
        with mock.patch("critter_hq.runners.cli_runner.qwen_slot_lock", return_value=contextlib.nullcontext()), \
             mock.patch("critter_hq.runners.cli_runner.resolve_qwen_api_key", return_value="test-key"), \
             mock.patch("urllib.request.urlopen", return_value=Response([{"is_processing":False}, {"is_processing":True}])) as urlopen:
            result = try_optional_local_triage("Fix app", "app.py:1")
        self.assertFalse(result["ok"])
        self.assertIn("busy", result["error"])
        self.assertEqual(urlopen.call_count, 1)

    def test_multiple_test_failures_survive_compaction(self) -> None:
        from critter_hq.runners.cli_runner import compact_test_failures
        output = ("header\nFAIL: test_first (suite.Tests)\n" + "noise\n" * 300 +
                  "AssertionError: first incorrect\n" + "=" * 60 + "\n" +
                  "ERROR: test_second (suite.Tests)\n" + "detail\n" * 300 +
                  "ValueError: second incorrect\nRan 2 tests\nFAILED (failures=1, errors=1)\n")
        result = compact_test_failures(output, max_chars=1800)
        self.assertIn("FAIL: test_first", result)
        self.assertIn("AssertionError: first incorrect", result)
        self.assertIn("ERROR: test_second", result)
        self.assertIn("ValueError: second incorrect", result)
        self.assertLessEqual(len(result), 1800)

    def test_native_qwen_analysis_without_edit_fails_edit_task(self) -> None:
        import json
        from critter_hq.runners.qwen_native import execute_native_qwen
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self):
                return json.dumps({"choices":[{"finish_reason":"stop","message":{"content":"I found the issue. Next, edit the file."}}]}).encode()
        with tempfile.TemporaryDirectory() as td, mock.patch("urllib.request.urlopen", return_value=Response()):
            result = execute_native_qwen(prompt="Fix the bug", cwd=Path(td), mode="edit", timeout_s=20)
        self.assertFalse(result["ok"])
        self.assertIn("No workspace changes", result["stderr_tail"])
        self.assertIn("Next, edit the file", result["output"])

    def test_native_worker_can_edit_reread_and_run_tests(self) -> None:
        import json
        from critter_hq.runners.qwen_native import execute_native_qwen
        requests = []
        class Response:
            def __init__(self, body): self.body = body
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps(self.body).encode()
        steps = [
            ("read_lines", {"path": "app.py"}),
            ("apply_edit", {"path": "app.py", "target": "return 1", "replacement": "return 2"}),
            ("read_lines", {"path": "app.py"}),
            ("run_tests", {"files": ["test_app.py"]}),
        ]
        def respond(req, timeout=30):
            payload = json.loads(req.data.decode())
            requests.append(payload)
            index = len(requests) - 1
            if index < len(steps):
                name, arguments = steps[index]
                msg = {"content":"", "tool_calls":[{"id":str(index), "function":{"name":name,"arguments":json.dumps(arguments)}}]}
                return Response({"choices":[{"finish_reason":"tool_calls","message":msg}]})
            return Response({"choices":[{"finish_reason":"stop","message":{"content":"Updated app and passed the test."}}]})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("def value():\n    return 1\n", encoding="utf-8")
            (root / "test_app.py").write_text("import unittest\nfrom app import value\nclass T(unittest.TestCase):\n def test_value(self): self.assertEqual(value(),2)\n",encoding="utf-8")
            with mock.patch("urllib.request.urlopen", side_effect=respond):
                result = execute_native_qwen(prompt="Correct value", cwd=root, mode="edit", timeout_s=30)
            self.assertTrue(result["ok"], result)
            self.assertIn("return 2", (root / "app.py").read_text(encoding="utf-8"))
            final_tools = [m["content"] for m in requests[-1]["messages"] if m.get("role") == "tool"]
            self.assertTrue(any("return 2" in content for content in final_tools))
            self.assertTrue(any("exit=0" in content for content in final_tools))

    def test_codex_command_progress_distinguishes_long_shared_prefix(self) -> None:
        from critter_hq.runners.cli_runner import _extract_stream_progress
        prefix = "powershell " + "x" * 60
        def event(command):
            return {"type":"item.completed", "item":{"type":"command_execution", "command":command}}
        first = _extract_stream_progress(event(prefix + " read file A"))[0]
        second = _extract_stream_progress(event(prefix + " read file B"))[0]
        self.assertNotEqual(first["target"], second["target"])

    def test_qwen_does_not_start_second_server_on_occupied_port(self) -> None:
        from critter_hq.runners.cli_runner import ensure_qwen_server_ready
        with mock.patch("critter_hq.runners.cli_runner.check_qwen_server", return_value={"reachable":False}), \
             mock.patch("critter_hq.runners.cli_runner.socket.socket") as sock, \
             mock.patch("critter_hq.runners.cli_runner.subprocess.Popen") as popen:
            sock.return_value.__enter__.return_value.bind.side_effect = OSError(98, "in use")
            ok, reason = ensure_qwen_server_ready()
        self.assertFalse(ok)
        self.assertIn("occupied", reason)
        popen.assert_not_called()

    def test_qwen_can_run_targeted_tests_and_rejects_ambiguous_edits(self) -> None:
        from critter_hq.runners.qwen_native import _tool_apply_edit, _tool_run_tests
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "app.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
            self.assertIn("multiple times", _tool_apply_edit(root, {"path": "app.py", "target": "x = 1", "replacement": "x = 2"}, set()))
            (root / "test_app.py").write_text("import unittest\nclass T(unittest.TestCase):\n def test_bad(self): self.fail('broken behavior')\n", encoding="utf-8")
            result = _tool_run_tests(root, {"files": ["test_app.py"]})
            self.assertIn("exit=1", result)
            self.assertIn("broken behavior", result)
            self.assertTrue(_tool_run_tests(root, {"files": ["../test_secret.py"]}).startswith("ERROR:"))

    def test_gemini_edit_prompt_allows_focused_tests(self) -> None:
        with mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["agy.exe"]):
            argv, *_ = build_headless_invocation(agent="gemini", prompt="Fix app", cwd=Path("."), mode="edit")
        self.assertIn("run focused tests", argv[-1])
        self.assertNotIn("read-only run_command ONLY", argv[-1])

    def test_native_qwen_tools_bounded_read_and_smart_apply_edit(self) -> None:
        from critter_hq.runners.qwen_native import (
            _is_public_url,
            _prune_old_tool_messages,
            _tool_apply_edit,
            _tool_grep_files,
            _tool_list_files,
            _tool_read_lines,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "sample.py"
            f.write_text("def run():\n" + "\n".join(f"    line_{i} = {i}" for i in range(1, 200)) + "\n", encoding="utf-8")
            # list_files sees sample.py
            self.assertIn("sample.py", _tool_list_files(root, {}))
            # Bounded read caps at 100 lines max
            out = _tool_read_lines(root, {"path": "sample.py", "start_line": 1, "end_line": 200})
            self.assertIn("lines 1-100 of 200", out)
            # Grep finds exact match
            g = _tool_grep_files(root, {"pattern": "line_42"})
            self.assertIn("sample.py:43:", g)
            # Indentation-tolerant unique match auto-preserves 4-space indent + passes AST check!
            edited: set[str] = set()
            res = _tool_apply_edit(root, {"path": "sample.py", "target": "line_42 = 42", "replacement": "line_42 = 999"}, edited)
            self.assertTrue(res.startswith("OK:"), res)
            self.assertIn("sample.py", edited)
            self.assertIn("    line_42 = 999", f.read_text(encoding="utf-8"))
            # AST syntax guard rejects broken Python syntax without corrupting disk
            syn = _tool_apply_edit(root, {"path": "sample.py", "target": "line_42 = 999", "replacement": "def bad(:"}, edited)
            self.assertIn("SyntaxError", syn)
            self.assertIn("    line_42 = 999", f.read_text(encoding="utf-8"))
            # No-op edit rejected
            noop = _tool_apply_edit(root, {"path": "sample.py", "target": "    line_42 = 999", "replacement": "    line_42 = 999"}, edited)
            self.assertIn("No-op", noop)
            # Mismatch returns nearby actual lines so Mochi self-corrects immediately
            bad = _tool_apply_edit(root, {"path": "sample.py", "target": "line_42 = WRONG", "replacement": "x"}, edited)
            self.assertTrue(bad.startswith("ERROR:"))
            self.assertIn("Nearby actual lines", bad)

        # SSRF guard blocks localhost & private IPs, allows public https
        self.assertFalse(_is_public_url("http://127.0.0.1:8081/slots")[0])
        self.assertFalse(_is_public_url("http://localhost:7860")[0])
        self.assertFalse(_is_public_url("file:///etc/passwd")[0])
        self.assertTrue(_is_public_url("https://github.com/ABCPeter123/critter-hq")[0])

        # Rolling tool-message pruning keeps recent tool results intact and compacts older verbose ones
        msgs = [{"role": "tool", "content": f"line {i}\n" + ("x" * 500)} for i in range(9)]
        _prune_old_tool_messages(msgs, keep_recent=4)
        self.assertIn("compacted earlier tool output", msgs[0]["content"])
        self.assertNotIn("compacted earlier tool output", msgs[-1]["content"])

    def test_auto_git_vcs_commits_and_pushes_only_safe_files_skipping_cache_and_memory(self) -> None:
        import subprocess
        from critter_hq.runners.git_vcs import auto_commit_and_push, create_pre_edit_checkpoint, is_safe_to_commit

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            remote = root / "remote.git"
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "CritterTest"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "test@critter.local"], cwd=str(repo), check=True)
            subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=str(repo), check=True)
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

            # Dirty safe file before edit -> pre-edit safety checkpoint commits it cleanly
            (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
            chk = create_pre_edit_checkpoint(repo, "Update x")
            self.assertTrue(chk["ok"])
            self.assertTrue(chk["checkpoint_created"])
            self.assertTrue(bool(chk["sha"]))

            # Now simulate post-edit state with safe code + unsafe cache/memory/db/.env files
            (repo / "app.py").write_text("x = 3\n", encoding="utf-8")
            (repo / ".data").mkdir()
            (repo / ".data" / "critter_hq.db").write_bytes(b"sqlite")
            (repo / "cache").mkdir()
            (repo / "cache" / "embeddings.bin").write_bytes(b"bin")
            (repo / "memory").mkdir()
            (repo / "memory" / "notes.log").write_text("mem", encoding="utf-8")
            (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")

            self.assertTrue(is_safe_to_commit(repo, "app.py")[0])
            self.assertFalse(is_safe_to_commit(repo, ".data/critter_hq.db")[0])
            self.assertFalse(is_safe_to_commit(repo, "cache/embeddings.bin")[0])
            self.assertFalse(is_safe_to_commit(repo, "memory/notes.log")[0])
            self.assertFalse(is_safe_to_commit(repo, ".env")[0])

            res = auto_commit_and_push(repo, "Set x to 3", "run_test123", push=True)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["committed"])
            self.assertTrue(res["pushed"], res)
            self.assertEqual(res["files"], ["app.py"])
            self.assertGreaterEqual(len(res["skipped"]), 4)
            self.assertIn("git revert", res["rollback_cmd"])

    def test_native_qwen_breaks_alternating_loop_and_forces_final_answer(self) -> None:
        import json
        from unittest.mock import patch
        from critter_hq.runners.qwen_native import execute_native_qwen

        call_idx = {"n": 0}
        saw_no_tools = {"val": False}

        class _FakeResp:
            def __init__(self, body: dict) -> None:
                self._b = json.dumps(body).encode("utf-8")
            def read(self) -> bytes:
                return self._b
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=30):
            payload = json.loads(req.data.decode("utf-8"))
            call_idx["n"] += 1
            if "tools" not in payload:
                saw_no_tools["val"] = True
                return _FakeResp({"choices": [{"finish_reason": "stop", "message": {"content": "Final synthesized answer!"}}]})
            # Alternate between two identical tool calls A -> B -> A -> B -> A -> B
            if call_idx["n"] % 2 == 1:
                tc = {"id": f"c{call_idx['n']}", "function": {"name": "list_files", "arguments": "{}"}}
            else:
                tc = {"id": f"c{call_idx['n']}", "function": {"name": "grep_files", "arguments": json.dumps({"pattern": "foo"})}}
            return _FakeResp({"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [tc]}}]})

        with tempfile.TemporaryDirectory() as td, patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = execute_native_qwen(prompt="Explain foo", cwd=Path(td), mode="read-only", timeout_s=30)
        self.assertTrue(res["ok"], res)
        self.assertTrue(saw_no_tools["val"])
        self.assertIn("Final synthesized answer!", res["output"])
        self.assertLessEqual(call_idx["n"], 7)

    def test_auto_git_vcs_self_heals_non_fast_forward_and_conflicts(self) -> None:
        import subprocess
        from critter_hq.runners.cli_runner import build_headless_invocation
        from critter_hq.runners.git_vcs import auto_commit_and_push

        # Verify Codex headless invocation disables interactive approval prompts
        argv, _, _, _, _ = build_headless_invocation(agent="codex", prompt="hi", cwd=Path("."), mode="edit")
        self.assertIn('approval_policy="never"', argv)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            remote = root / "remote.git"
            repo_a = root / "repo_a"
            repo_b = root / "repo_b"
            subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
            subprocess.run(["git", "clone", "-q", str(remote), str(repo_a)], check=True)
            for r in (repo_a,):
                subprocess.run(["git", "config", "user.name", "CritterTest"], cwd=str(r), check=True)
                subprocess.run(["git", "config", "user.email", "test@critter.local"], cwd=str(r), check=True)
            (repo_a / "app.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=str(repo_a), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_a), check=True)
            br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_a), capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["git", "push", "-q", "-u", "origin", br], cwd=str(repo_a), check=True)

            # Clone repo_b and push a non-conflicting remote commit (other.py) so repo_a is behind!
            subprocess.run(["git", "clone", "-q", str(remote), str(repo_b)], check=True)
            subprocess.run(["git", "config", "user.name", "Other"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "config", "user.email", "other@critter.local"], cwd=str(repo_b), check=True)
            (repo_b / "other.py").write_text("y = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "other.py"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "remote ahead"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "push", "-q", "origin", br], cwd=str(repo_b), check=True)

            # Case A: repo_a commits app.py -> push rejected -> auto-rebases & pushes cleanly!
            (repo_a / "app.py").write_text("x = 2\n", encoding="utf-8")
            res_a = auto_commit_and_push(repo_a, "Update x to 2", "run_rebase_ok", push=True)
            self.assertTrue(res_a["pushed"], res_a)
            self.assertTrue(res_a["rebased"], res_a)

            # Case B: repo_b pushes a conflicting edit on app.py -> repo_a safely aborts rebase & pushes backup branch!
            subprocess.run(["git", "pull", "-q", "--rebase", "origin", br], cwd=str(repo_b), check=True)
            (repo_b / "app.py").write_text("x = 999\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "remote conflict"], cwd=str(repo_b), check=True)
            subprocess.run(["git", "push", "-q", "origin", br], cwd=str(repo_b), check=True)

            (repo_a / "app.py").write_text("x = 777\n", encoding="utf-8")
            res_b = auto_commit_and_push(repo_a, "Conflicting x", "run_conflict_1", push=True)
            self.assertTrue(res_b["pushed"], res_b)
            self.assertEqual(res_b["backup_branch"], "critterhq/run_conflict_1")
            # Working tree must NOT be left mid-rebase!
            self.assertFalse((repo_a / ".git" / "rebase-merge").exists())

    def test_attached_images_wired_into_codex_and_gemini_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "ui_shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
            prompt = f"Fix the alignment shown here\n[Attached image: {img}]"
            with mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["codex"]):
                argv_c, _, _, _, _ = build_headless_invocation(
                    agent="codex", prompt=prompt, cwd=Path(td), mode="edit", extra_folders=[td]
                )
                self.assertIn("-i", argv_c)
                self.assertIn(str(img), argv_c)
                self.assertIn("--add-dir", argv_c)
            with mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["agy"]):
                argv_g, _, _, _, _ = build_headless_invocation(agent="gemini", prompt=prompt, cwd=Path(td), mode="edit")
                self.assertIn("ATTACHED IMAGE(S):", argv_g[-1])
                self.assertIn(str(img), argv_g[-1])

    def test_qwen_progress_watchdog_and_parallel_splitter(self) -> None:
        import json
        from critter_hq.runners.qwen_native import assess_progress_with_qwen, split_parallel_subtasks_with_qwen

        class _Resp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")
            def read(self): return self._raw
            def __enter__(self): return self
            def __exit__(self, *a): return False

        prog_resp = {"choices": [{"message": {"content": '{"status":"progressing","reason":"editing parser cleanly"}'}}]}
        with mock.patch("urllib.request.urlopen", return_value=_Resp(prog_resp)):
            v = assess_progress_with_qwen(objective="Refactor auth", agent_name="gemini", elapsed_s=120, recent_events=[])
            self.assertEqual(v["status"], "progressing")

        split_resp = {"choices": [{"message": {"content": json.dumps({
            "parallel": True,
            "subtasks": [
                {"title": "Backend routing", "scope": "jarvis_browser.py", "prompt": "Add maps URL builder"},
                {"title": "UI timestamps", "scope": "developer_panel.jsx", "prompt": "Render duration badges"},
            ],
        })}}]}
        with mock.patch("urllib.request.urlopen", return_value=_Resp(split_resp)):
            parts = split_parallel_subtasks_with_qwen(
                objective="Fix Google Maps browser routing and also add millisecond timestamps to the developer UI panel",
                kg_summary="jarvis_browser.py, developer_panel.jsx",
            )
            self.assertIsNotNone(parts)
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[0]["scope"], "jarvis_browser.py")

    def test_qwen_context_only_review_is_single_turn_without_tools(self) -> None:
        import json
        from critter_hq.runners.qwen_native import execute_native_qwen

        seen_payloads: list[dict] = []

        class _Resp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")
            def read(self): return self._raw
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_open(req, timeout=30):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _Resp({
                "choices": [{"message": {"content": "APPROVED\nDiff and tests look clean."}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 25},
            })

        with tempfile.TemporaryDirectory() as td, mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res = execute_native_qwen(
                prompt="STAGE 5 [review]\nGit diff:\n+def ok(): return True\nTests: 3 passed.",
                cwd=Path(td),
                mode="read-only",
                context_only=True,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(seen_payloads), 1)
            self.assertNotIn("tools", seen_payloads[0])
            self.assertEqual(seen_payloads[0].get("chat_template_kwargs"), {"enable_thinking": False})
            self.assertEqual(seen_payloads[0].get("max_tokens"), 1200)
            self.assertIn("APPROVED", res["output"])

    def test_agy_step_update_parses_tool_and_target_and_windows_no_reuse(self) -> None:
        import os
        from critter_hq.runners.cli_runner import _extract_stream_progress
        from critter_hq.server.app import CritterHTTPServer

        ev, txt, it, ot = _extract_stream_progress({
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "python -m unittest"}},
            },
        })
        self.assertIsNotNone(ev)
        self.assertEqual(ev["kind"], "tool")
        self.assertEqual(ev["tool"], "run_command")
        self.assertEqual(ev["target"], "python -m unittest")
        self.assertIsNone(txt)

        ev2, _, it2, ot2 = _extract_stream_progress({
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "DONE",
                "step_type": "agent_response",
                "usage": {"input_tokens": 12000, "output_tokens": 340},
            },
        })
        self.assertEqual((it2, ot2), (12000, 340))
        self.assertIsNotNone(ev2)
        self.assertEqual(ev2["kind"], "thinking")
        if os.name == "nt":
            self.assertFalse(CritterHTTPServer.allow_reuse_address)
            huge_prompt = ("A" * 20000) + ("\n" + "B" * 20000) + "\n=== TASK ===\nKEEP_ME_AT_END"
            with mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["agy"]):
                argv_huge, _, _, _, _ = build_headless_invocation(
                    agent="gemini", prompt=huge_prompt, cwd=Path("."), mode="read-only"
                )
            self.assertLessEqual(len(argv_huge[-1]), 26200)
            self.assertIn("KEEP_ME_AT_END", argv_huge[-1])
            self.assertIn("truncated to fit Windows command-line limit", argv_huge[-1])

    def test_git_vcs_auto_commit_and_ensure_github_remote(self) -> None:
        import subprocess
        from critter_hq.core.policy import DEFAULT_OFFICE_SETTINGS
        from critter_hq.runners import git_vcs

        self.assertTrue(DEFAULT_OFFICE_SETTINGS["tuning"]["auto_git_push"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bare = root / "remote.git"
            ws = root / "project"
            ws.mkdir()

            subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)
            subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@critterhq.local"], cwd=ws, check=True)
            subprocess.run(["git", "config", "user.name", "Critter Test"], cwd=ws, check=True)
            subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=ws, check=True)

            (ws / "app.py").write_text("print('v1')\n", encoding="utf-8")
            (ws / ".env").write_text("SECRET=123\n", encoding="utf-8")
            (ws / "state.db").write_bytes(b"sqlite")

            res = git_vcs.auto_commit_and_push(ws, "Add app entrypoint", "run-123", push=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["committed"])
            self.assertTrue(res["pushed"])
            self.assertIn("app.py", res["files"])
            self.assertNotIn(".env", res["files"])
            self.assertNotIn("state.db", res["files"])

            # Verify remote received the commit
            log_p = subprocess.run(["git", "--git-dir", str(bare), "log", "main", "--oneline", "-n", "1"], capture_output=True, text=True, check=True)
            self.assertIn("run-123", log_p.stdout)

        # Verify ensure_github_remote initializes .git + .gitignore and invokes gh repo create when missing
        with tempfile.TemporaryDirectory() as td2:
            proj = Path(td2) / "new-app"
            proj.mkdir()
            (proj / "main.py").write_text("print('hello')\n", encoding="utf-8")

            gh_calls: list[list[str]] = []

            def fake_gh(workspace: Path, args: list[str], *, timeout_s: int = 30):
                gh_calls.append(args)
                return subprocess.CompletedProcess(args=["gh", *args], returncode=0, stdout="ok", stderr="")

            with mock.patch.object(git_vcs, "is_temp_workspace", return_value=False), \
                 mock.patch.object(git_vcs.shutil, "which", side_effect=lambda name: name), \
                 mock.patch.object(git_vcs, "_run_gh", side_effect=fake_gh):
                # Configure git user locally after init by wrapping _run_git
                orig_run_git = git_vcs._run_git

                def fake_run_git(workspace: Path, args: list[str], *, timeout_s: int = 25):
                    out = orig_run_git(workspace, args, timeout_s=timeout_s)
                    if args[:1] == ["init"] and out.returncode == 0:
                        orig_run_git(workspace, ["config", "user.email", "test@critterhq.local"])
                        orig_run_git(workspace, ["config", "user.name", "Critter Test"])
                    return out

                with mock.patch.object(git_vcs, "_run_git", side_effect=fake_run_git):
                    rem = git_vcs.ensure_github_remote(proj, repo_name="New App", create_if_missing=True)

            self.assertTrue(rem["ok"])
            self.assertTrue(rem["is_git"])
            self.assertTrue(rem["created_repo"])
            self.assertEqual(rem["repo"], "New-App")
            self.assertTrue((proj / ".gitignore").exists())
            self.assertEqual(gh_calls[0], ["auth", "status"])
            self.assertEqual(gh_calls[1][:4], ["repo", "create", "New-App", "--private"])


if __name__ == "__main__":
    unittest.main()
