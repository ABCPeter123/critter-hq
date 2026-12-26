"""Lauren Tan regression tests: stdin prompt safety, speech-to-GC mirroring, and orphan recovery."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from critter_hq.runners.cli_runner import build_headless_invocation
from critter_hq.store.db import CritterStore


class TestRunnerAndDiagnostics(unittest.TestCase):
    @mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["node.exe", "cli-entry.js"])
    def test_qwen_multiline_prompt_goes_via_stdin_never_argv(self, _mock_exec: mock.Mock) -> None:
        multiline = "Line 1: KG context\nLine 2: Real user task"
        argv, stdin_text, _env, model, _sec = build_headless_invocation(
            agent="qwen", prompt=multiline, cwd=Path("."), mode="read-only"
        )
        self.assertEqual(model, "local-agent")
        self.assertEqual(stdin_text, multiline)
        self.assertIn("--bare", argv)
        self.assertIn("stream-json", argv)
        # Prompt must NEVER be passed as an argv element (prevents Windows .cmd \n truncation!)
        self.assertFalse(any("\n" in a for a in argv))

    @mock.patch("critter_hq.runners.cli_runner.resolve_executable", return_value=["codex.cmd"])
    def test_codex_multiline_prompt_goes_via_stdin_dash(self, _mock_exec: mock.Mock) -> None:
        multiline = "Line 1\nLine 2: Review this"
        argv, stdin_text, _env, _model, _sec = build_headless_invocation(
            agent="codex", prompt=multiline, cwd=Path("."), mode="read-only"
        )
        self.assertEqual(stdin_text, multiline)
        self.assertEqual(argv[-1], "-")
        self.assertIn("--json", argv)
        self.assertFalse(any("\n" in a for a in argv))

    def test_speech_bubbles_mirror_to_groupchat_and_deduplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "proj"
            ws.mkdir()
            store = CritterStore(root / "t.db")
            try:
                off = store.register_office("Proj", ws)
                oid = off["office_id"]
                store.set_agent_presence(oid, "orchestrator", state="waking", bubble="Checking the cabinets now!")
                store.set_agent_presence(oid, "orchestrator", state="waking", bubble="Checking the cabinets now!")  # duplicate
                store.set_agent_presence(oid, "qwen", state="coding", bubble="Editing monitor.py!")
                msgs = store.list_messages(oid, limit=20)
                bodies = [m["body"] for m in msgs]
                self.assertEqual(bodies.count("Checking the cabinets now!"), 1)
                self.assertIn("Editing monitor.py!", bodies)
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


if __name__ == "__main__":
    unittest.main()
