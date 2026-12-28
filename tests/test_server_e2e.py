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
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_full_office_lifecycle_and_sse(self) -> None:
        # 1. Static UI & cozy office illustration load
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("CritterHQ", html)
        self.assertIn("officeCanvas", html)
        self.assertIn("kgCanvas", html)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/assets/office-bg.jpg", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertGreater(len(resp.read()), 10000)

        # 2. Register an Office -> auto-indexes SQLite KG
        code, created = self._post("/api/offices", {"name": "Demo Office", "workspace_path": str(self.ws)})
        self.assertEqual(code, 201)
        oid = created["office"]["office_id"]
        self.assertEqual(created["kg"]["total_files"], 1)

        # 2b. Visual KG endpoint returns nodes + symbols
        _, graph_raw = self._get(f"/api/offices/{oid}/kg/graph")
        graph_data = json.loads(graph_raw)
        self.assertTrue(graph_data["ok"])
        self.assertEqual(graph_data["node_count"], 1)
        self.assertEqual(graph_data["nodes"][0]["id"], "voice.py")

        # 2c. Switch orchestrator mode cleanly
        code, orch_res = self._post(f"/api/offices/{oid}/orchestrator", {"mode": "llm-qwen"})
        self.assertEqual(code, 200)
        self.assertEqual(orch_res["office"]["orchestrator_mode"], "llm-qwen")
        self._post(f"/api/offices/{oid}/orchestrator", {"mode": "deterministic"})

        # 2d. Disable Codex via settings API and confirm deterministic block + telemetry API
        code, set_res = self._post(f"/api/offices/{oid}/settings", {"providers": {"codex": {"enabled": False}}})
        self.assertEqual(code, 200)
        self.assertFalse(set_res["settings"]["providers"]["codex"]["enabled"])
        with self.assertRaises(Exception):
            self._post(f"/api/offices/{oid}/prompt", {"objective": "Use codex", "strategy": "codex-only"})

        _, tel_raw = self._get(f"/api/offices/{oid}/telemetry")
        tel = json.loads(tel_raw)
        self.assertTrue(tel["ok"])
        self.assertIn("cpu", tel)
        self.assertIn("ram", tel)
        self.assertIn("gpu", tel)
        self.assertIn("qwen_server", tel)
        self.assertIn("usage", tel)
        self.assertIn("subscription_quotas", tel)

        # 2e. Qwen server status + Direct PowerShell + AI shell assist endpoints
        _, qs_raw = self._get("/api/qwen-server/status")
        self.assertTrue(json.loads(qs_raw)["ok"])

        code, sh_res = self._post(f"/api/offices/{oid}/shell/exec", {"command": "echo CRITTER_SHELL_OK"})
        self.assertEqual(code, 200)
        self.assertTrue(sh_res["ok"])
        self.assertIn("CRITTER_SHELL_OK", sh_res["stdout"])

        code, ai_res = self._post(f"/api/offices/{oid}/shell/assist", {"intent": "list python files"})
        self.assertEqual(code, 200)
        self.assertTrue(ai_res["ok"])
        self.assertTrue(bool(ai_res["command"]))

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

        # 6. Instagram-style group chat threads lifecycle & per-thread filtering
        status, created_t = self._post(
            f"/api/offices/{oid}/threads",
            {"title": "Voice & Mic", "topic": "Audio pipeline", "avatar_emoji": "🎙️"},
        )
        self.assertEqual(status, 201)
        tid = created_t["thread"]["thread_id"]
        status, st_raw = self._get(f"/api/offices/{oid}/state?thread_id={tid}")
        self.assertEqual(status, 200)
        st_thread = json.loads(st_raw)
        self.assertEqual(st_thread["active_thread_id"], tid)
        self.assertEqual(st_thread["messages"], [])  # isolated from general thread!
        self.assertGreaterEqual(len(st_thread["threads"]), 2)
        with self.assertRaises(urllib.error.HTTPError) as ctx_err:
            self._post(f"/api/offices/{oid}/threads/general/delete", {})
        self.assertEqual(ctx_err.exception.code, 400)  # cannot delete General Lounge
        status, del_ok = self._post(f"/api/offices/{oid}/threads/{tid}/delete", {})
        self.assertEqual(status, 200)
        self.assertTrue(del_ok["deleted"])

        # 7. Image upload & serving endpoint works end-to-end
        png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        status, up = self._post(f"/api/offices/{oid}/uploads", {"filename": "shot.png", "data_url": png_1x1})
        self.assertEqual(status, 201)
        self.assertTrue(up["ok"])
        self.assertTrue(Path(up["path"]).is_file())
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{up['url']}", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.read().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
