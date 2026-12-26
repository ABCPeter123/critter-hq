"""Lauren Tan Tier-3 Real Runtime Verification: boots live HTTP/SSE server and exercises UI + APIs."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from critter_hq.runners.cli_runner import RunResult
from critter_hq.server.app import CritterApp, create_server


class StubRunner:
    def execute(self, *, agent, prompt, cwd, mode="read-only", model=None, effort="low", timeout_s=180, allow_high_cost=False) -> RunResult:
        return RunResult(ok=True, agent=agent, model="stub-model", effort=effort, exit_code=0, duration_s=0.01, output=f"Stub {agent} verified.")


class TestServerE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "demo_office"
        self.ws.mkdir()
        (self.ws / "voice.py").write_text("def start_mic():\n    return True\n", encoding="utf-8")

        self.app = CritterApp(self.root / "e2e.db", runner=StubRunner())
        self.httpd = create_server("127.0.0.1", 0, self.app)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.app.close()
        self.tmp.cleanup()

    def _get(self, path: str) -> tuple[int, str]:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_full_office_lifecycle_and_sse(self) -> None:
        # 1. Static UI loads
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("CritterHQ", html)
        self.assertIn("officeCanvas", html)

        # 2. Register an Office -> auto-indexes SQLite KG
        code, created = self._post("/api/offices", {"name": "Demo Office", "workspace_path": str(self.ws)})
        self.assertEqual(code, 201)
        oid = created["office"]["office_id"]
        self.assertEqual(created["kg"]["total_files"], 1)

        # 3. Search KG cabinet
        _, kg_raw = self._get(f"/api/offices/{oid}/kg/search?q=start_mic")
        kg_data = json.loads(kg_raw)
        self.assertTrue(kg_data["ok"])
        self.assertIn("voice.py", kg_data["context_packet"]["packet"])

        # 4. Send Boss prompt -> Pip runs stub qwen-then-gemini chain
        code, res = self._post(
            f"/api/offices/{oid}/prompt",
            {"objective": "Verify start_mic()", "strategy": "qwen-then-gemini", "mode": "read-only"},
        )
        self.assertEqual(code, 202)
        self.assertEqual(len(res["tasks"]), 2)

        # Wait briefly for background stub thread to finish
        for _ in range(30):
            _, state_raw = self._get(f"/api/offices/{oid}/state")
            state = json.loads(state_raw)
            if all(t["status"] == "completed" for t in state["tasks"]):
                break
            time.sleep(0.05)

        self.assertTrue(all(t["status"] == "completed" for t in state["tasks"]))
        self.assertTrue(any(m["msg_type"] == "worker_done" for m in state["messages"]))

        # 5. SSE stream emits recorded office events
        status, sse_body = self._get(f"/api/offices/{oid}/events?since=0&once=1")
        self.assertEqual(status, 200)
        self.assertIn("event: presence", sse_body)


if __name__ == "__main__":
    unittest.main()
