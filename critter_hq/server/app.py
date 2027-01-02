"""Stdlib ThreadingHTTPServer + SSE live event stream + Telemetry & Crew Policy API for CritterHQ."""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import secrets
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from critter_hq import __version__
from critter_hq.core.models import DEFAULT_CREW, ORCHESTRATOR_MODES
from critter_hq.core.policy import MODEL_CATALOG, TASK_TYPES
from critter_hq.kg.query import build_context_packet, get_blast_radius, get_graph_overview, get_visual_graph, search_symbols
from critter_hq.orchestrator.engine import OfficeOrchestrator
from critter_hq.runners.app_preview import AppPreviewManager
from critter_hq.runners.cli_runner import AgentRunner, HeadlessCLIRunner, doctor_status
from critter_hq.runners.qwen_server import qwen_server_status, restart_qwen_server, start_qwen_server, stop_qwen_server
from critter_hq.runners.shell_runner import OfficeShellManager
from critter_hq.store.db import CritterStore
from critter_hq.telemetry.monitor import TelemetryCollector

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "ui"


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds the configured size limit."""


class CritterApp:
    """Application container holding the SQLite store, TelemetryCollector, and Pip orchestrator."""

    def __init__(self, db_path: Path | str, runner: AgentRunner | None = None, ui_dir: Path | None = None) -> None:
        self.store = CritterStore(db_path)
        self.store.recover_orphaned_runs()
        self.telemetry = TelemetryCollector(self.store)
        if runner is None:
            self.telemetry.get_codex_guard_quota()
        self.shells = OfficeShellManager()
        self.ui_dir = ui_dir or UI_DIR
        base_data = (REPO_ROOT / ".data") if str(db_path) == ":memory:" else Path(db_path).resolve().parent
        self.upload_dir = base_data / "uploads"
        self.preview_manager = AppPreviewManager(base_data / "previews")
        self.orchestrator = OfficeOrchestrator(
            self.store,
            runner=runner or HeadlessCLIRunner(
                codex_quota_provider=self.telemetry.get_codex_guard_quota,
                quota_provider=self.telemetry.get_quota_snapshot,
            ),
            quota_provider=self.telemetry.get_quota_snapshot,
            preview_manager=self.preview_manager,
        )

    def close(self) -> None:
        self.preview_manager.stop_all()
        self.store.close()


def _make_handler(app: CritterApp):
    class CritterHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path, cache: str = "no-cache", allowed_root: Path | None = None) -> None:
            root = (allowed_root or app.ui_dir).resolve()
            resolved = file_path.resolve()
            if not str(resolved).startswith(str(root)) or not resolved.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                return
            content = resolved.read_bytes()
            ctype, _ = mimetypes.guess_type(str(resolved))
            header_type = ctype or "application/octet-stream"
            if header_type.startswith("text/") or header_type in ("application/javascript", "application/json"):
                header_type += "; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", header_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(content)

        def _read_json_body(self, max_bytes: int = 1024 * 1024) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > max_bytes:
                raise PayloadTooLargeError(f"Payload too large (max {max_bytes} bytes)")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._send_file(app.ui_dir / "index.html")
                return
            if path in ("/styles.css", "/app.js", "/kg_view.js", "/monitor_view.js", "/terminal_view.js"):
                self._send_file(app.ui_dir / path.lstrip("/"))
                return
            if path.startswith("/assets/"):
                rel = path[len("/assets/"):]
                if ".." not in rel and "/" not in rel and "\\" not in rel:
                    self._send_file(app.ui_dir / "assets" / rel, cache="public, max-age=3600")
                    return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "version": __version__, "offices": len(app.store.list_offices())})
                return
            if path == "/api/doctor":
                self._send_json(HTTPStatus.OK, doctor_status())
                return
            if path == "/api/qwen-server/status":
                self._send_json(HTTPStatus.OK, qwen_server_status())
                return
            if path == "/api/telemetry":
                oid = (qs.get("office_id") or [None])[0]
                refresh = (qs.get("refresh") or ["0"])[0] == "1"
                self._send_json(HTTPStatus.OK, app.telemetry.snapshot(office_id=oid, force_quota_refresh=refresh))
                return
            if path.startswith("/api/logs/"):
                fname = path[len("/api/logs/"):]
                if ".." not in fname and "/" not in fname and "\\" not in fname and fname.endswith(".json"):
                    lp = (app.orchestrator.log_dir / fname).resolve()
                    if str(lp).startswith(str(app.orchestrator.log_dir.resolve())) and lp.is_file():
                        self._send_json(HTTPStatus.OK, {"ok": True, "filename": fname, "log": json.loads(lp.read_text(encoding="utf-8"))})
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Diagnostic log not found"})
                return
            if path == "/api/city":
                offices = app.store.list_offices()
                for office in offices:
                    oid = office["office_id"]
                    office["presence"] = app.store.get_office_presence(oid)
                    office["working"] = any(d["status"] == "running" for d in app.store.list_dispatches(oid, limit=25)) or any(p["state"] in ("coding", "reading_kg", "reviewing", "waking") for p in office["presence"])
                    office["reports"] = {t["thread_id"]: t["latest_report_id"] for t in app.store.list_threads(oid) if t["latest_report_id"]}
                districts = sorted({o["district"] for o in offices} | {"engineering"})
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "city_name": "CritterHQ",
                        "districts": districts,
                        "offices": offices,
                        "orchestrator_modes": list(ORCHESTRATOR_MODES),
                        "model_catalog": MODEL_CATALOG,
                        "task_types": list(TASK_TYPES),
                        "crew": [c.to_dict() for c in DEFAULT_CREW],
                    },
                )
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "offices":
                office_id = parts[2]
                office = app.store.get_office(office_id)
                if not office:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown office: {office_id}"})
                    return

                sub = "/".join(parts[3:])
                if sub == "state":
                    threads = app.store.list_threads(office_id)
                    req_tid = str((qs.get("thread_id") or [""])[0] or "").strip()
                    valid_tids = {t["thread_id"] for t in threads}
                    active_tid = req_tid if req_tid in valid_tids else "general"
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "office": office,
                            "model_catalog": MODEL_CATALOG,
                            "task_types": list(TASK_TYPES),
                            "presence": app.store.get_office_presence(office_id),
                            "tasks": app.store.list_tasks(office_id, limit=30),
                            "dispatches": app.store.list_dispatches(office_id, limit=25),
                            "checkpoints": app.store.list_checkpoints(office_id, limit=15),
                            "threads": threads,
                            "active_thread_id": active_tid,
                            "messages": app.store.list_messages(office_id, limit=60, thread_id=active_tid),
                            "milestones": app.store.list_milestones(office_id, limit=30),
                            "leases": app.store.list_leases(office_id),
                            "kg": get_graph_overview(app.store, office_id, limit=35),
                            "latest_seq": app.store.latest_event_seq(office_id),
                        },
                    )
                    return

                if sub == "threads":
                    self._send_json(HTTPStatus.OK, {"ok": True, "threads": app.store.list_threads(office_id)})
                    return

                if sub == "settings":
                    self._send_json(HTTPStatus.OK, {"ok": True, "settings": office["settings"], "model_catalog": MODEL_CATALOG})
                    return

                if sub == "telemetry":
                    refresh = (qs.get("refresh") or ["0"])[0] == "1"
                    self._send_json(HTTPStatus.OK, app.telemetry.snapshot(office_id=office_id, force_quota_refresh=refresh))
                    return

                if sub == "shell":
                    cwd = app.shells.get_cwd(office_id, office["workspace_path"])
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "cwd": str(cwd), "history": app.shells.get_history(office_id, limit=30)},
                    )
                    return

                if sub == "kg/graph":
                    max_nodes = min(140, max(10, int((qs.get("max_nodes") or ["75"])[0] or "75")))
                    self._send_json(HTTPStatus.OK, {"ok": True, **get_visual_graph(app.store, office_id, max_nodes=max_nodes)})
                    return

                if sub == "kg/search":
                    q = (qs.get("q") or [""])[0]
                    hits = search_symbols(app.store, office_id, q, limit=15)
                    packet = build_context_packet(app.store, office_id, q, max_chars=office["settings"]["tuning"]["kg_packet_chars"])
                    self._send_json(HTTPStatus.OK, {"ok": True, "hits": hits, "context_packet": packet})
                    return

                if sub == "kg/blast":
                    rel = (qs.get("path") or [""])[0]
                    deps = get_blast_radius(app.store, office_id, rel, max_depth=3)
                    self._send_json(HTTPStatus.OK, {"ok": True, "path": rel, "dependents": deps})
                    return

                if sub == "preview":
                    self._send_json(HTTPStatus.OK, app.preview_manager.get_status(office_id))
                    return

                if sub == "preview/screenshot":
                    shot = app.preview_manager.get_screenshot_path(office_id)
                    if not shot:
                        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "No preview screenshot yet."})
                        return
                    self._send_file(shot, cache="no-cache", allowed_root=app.preview_manager.preview_root)
                    return

                if sub.startswith("uploads/"):
                    fname = sub[len("uploads/"):]
                    if ".." not in fname and "/" not in fname and "\\" not in fname and fname:
                        office_uploads = app.upload_dir / office_id
                        self._send_file(office_uploads / fname, cache="public, max-age=3600", allowed_root=office_uploads)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Upload not found"})
                    return

                if sub == "events":
                    since = int((qs.get("since") or ["0"])[0] or "0")
                    once = (qs.get("once") or ["0"])[0] == "1"
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close" if once else "keep-alive")
                    if once:
                        self.close_connection = True
                    self.end_headers()
                    cursor = since
                    try:
                        deadline = time.monotonic() + (1.0 if once else 3600.0)
                        while time.monotonic() < deadline:
                            events = app.store.list_events_since(office_id, after_seq=cursor, limit=50)
                            if events:
                                for ev in events:
                                    cursor = ev["seq"]
                                    chunk = f"id: {ev['seq']}\nevent: {ev['event_type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                                    self.wfile.write(chunk.encode("utf-8"))
                                self.wfile.flush()
                            else:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                            if once:
                                break
                            time.sleep(0.35)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Route not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            max_bytes = 12 * 1024 * 1024 if path.endswith("/uploads") else 1024 * 1024
            try:
                body = self._read_json_body(max_bytes=max_bytes)
            except PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "error": str(exc)})
                return
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid request body: {exc}"})
                return

            if path == "/api/qwen-server/start":
                res = start_qwen_server()
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_GATEWAY, res)
                return
            if path == "/api/qwen-server/stop":
                res = stop_qwen_server()
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_GATEWAY, res)
                return
            if path == "/api/qwen-server/restart":
                res = restart_qwen_server()
                self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_GATEWAY, res)
                return
            if path == "/api/system/shutdown":
                stopped_runs = app.orchestrator.stop_all_offices()
                app.preview_manager.stop_all()
                stop_qwen = bool(body.get("stop_qwen", True))
                qwen_res = stop_qwen_server() if stop_qwen else {"ok": True, "skipped": True}
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "stopped_runs": stopped_runs,
                        "qwen": qwen_res,
                        "message": "CritterHQ and local Qwen server shutting down cleanly.",
                    },
                )
                srv_ref = self.server
                threading.Timer(0.35, srv_ref.shutdown).start()
                return

            if path == "/api/offices":
                name = str(body.get("name") or "").strip()
                ws = str(body.get("workspace_path") or "").strip()
                if not name or not ws:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "name and workspace_path are required."})
                    return
                if not Path(ws).is_dir():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Directory not found: {ws}"})
                    return
                office = app.store.register_office(
                    name,
                    ws,
                    district=str(body.get("district") or "engineering"),
                    description=str(body.get("description") or ""),
                )
                from critter_hq.runners.git_vcs import ensure_github_remote

                github_info = ensure_github_remote(Path(ws), repo_name=name, create_if_missing=True)
                kg_stats = app.orchestrator.ensure_indexed(office["office_id"])
                self._send_json(HTTPStatus.CREATED, {"ok": True, "office": office, "kg": kg_stats, "github": github_info})
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "offices":
                office_id = parts[2]
                action = "/".join(parts[3:])
                office = app.store.get_office(office_id)
                if not office:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown office: {office_id}"})
                    return

                if action == "shell/exec":
                    cmd = str(body.get("command") or "").strip()
                    timeout_s = max(5, min(300, int(body.get("timeout_s") or 60)))
                    res = app.shells.execute(office_id, cmd, default_cwd=office["workspace_path"], timeout_s=timeout_s)
                    self._send_json(HTTPStatus.OK, res.to_dict())
                    return

                if action == "shell/stop":
                    stopped = app.shells.stop_active(office_id)
                    self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                    return

                if action == "shell/clear":
                    app.shells.clear_history(office_id)
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                if action == "shell/assist":
                    intent = str(body.get("intent") or "").strip()
                    if not intent:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "intent is required."})
                        return
                    cwd = str(app.shells.get_cwd(office_id, office["workspace_path"]))
                    try:
                        res = app.orchestrator.assist_shell_command(
                            office_id=office_id,
                            intent=intent,
                            cwd=cwd,
                            last_command=str(body.get("last_command") or ""),
                            last_error=str(body.get("last_error") or ""),
                        )
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, res)
                    return

                if action == "index":
                    stats = app.orchestrator.ensure_indexed(office_id)
                    self._send_json(HTTPStatus.OK, {"ok": True, "kg": stats})
                    return

                if action == "settings":
                    try:
                        updated = app.store.update_office_settings(office_id, body)
                    except (ValueError, TypeError) as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True, "settings": updated})
                    return

                if action == "orchestrator":
                    mode = str(body.get("mode") or "").strip()
                    try:
                        updated = app.store.set_orchestrator_mode(office_id, mode)
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True, "office": updated})
                    return

                if action == "demo":
                    self._send_json(HTTPStatus.ACCEPTED, app.orchestrator.run_office_demo_async(office_id))
                    return

                if action == "stop":
                    stopped = app.orchestrator.stop_office_runs(office_id)
                    self._send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                    return

                if action == "preview/start":
                    rebuild = bool(body.get("rebuild", False))
                    run_qa = bool(body.get("run_qa", True))
                    res = app.preview_manager.start_preview(office_id, Path(office["workspace_path"]), rebuild=rebuild, run_qa=run_qa)
                    self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_GATEWAY, res)
                    return

                if action == "preview/stop":
                    res = app.preview_manager.stop_preview(office_id)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if action == "threads":
                    try:
                        thread = app.store.create_thread(
                            office_id,
                            str(body.get("title") or ""),
                            topic=str(body.get("topic") or ""),
                            avatar_emoji=str(body.get("avatar_emoji") or "💬"),
                        )
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.CREATED, {"ok": True, "thread": thread})
                    return

                if action.startswith("threads/") and action.endswith("/delete"):
                    tid = action[len("threads/") : -len("/delete")].strip("/")
                    try:
                        deleted = app.store.delete_thread(office_id, tid)
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True, "deleted": deleted})
                    return

                if action == "clear-chat":
                    tid = str(body.get("thread_id") or "").strip() or None
                    cleared = app.store.clear_messages(office_id, thread_id=tid)
                    self._send_json(HTTPStatus.OK, {"ok": True, "cleared": cleared})
                    return

                if action == "uploads":
                    data_url = str(body.get("data_url") or "").strip()
                    orig_name = Path(str(body.get("filename") or "upload.bin").strip()).name
                    m = re.match(r"^data:([a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$", data_url)
                    if not m:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid file data_url."})
                        return
                    try:
                        raw_bytes = base64.b64decode(m.group(2), validate=True)
                    except Exception:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid base64 file payload."})
                        return
                    if not raw_bytes or len(raw_bytes) > 8 * 1024 * 1024:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "File must be between 1 byte and 8 MB."})
                        return
                    suffix = re.sub(r"[^a-zA-Z0-9.]", "", Path(orig_name).suffix)[:12]
                    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(orig_name).stem).strip("_")[:40] or "upload"
                    safe_name = f"{int(time.time())}_{secrets.token_hex(3)}_{stem}{suffix}"
                    target_dir = app.upload_dir / office_id
                    target_dir.mkdir(parents=True, exist_ok=True)
                    target_path = target_dir / safe_name
                    target_path.write_bytes(raw_bytes)
                    self._send_json(
                        HTTPStatus.CREATED,
                        {
                            "ok": True,
                            "filename": safe_name,
                            "url": f"/api/offices/{office_id}/uploads/{safe_name}",
                            "path": str(target_path),
                            "size": len(raw_bytes),
                            "content_type": m.group(1),
                        },
                    )
                    return

                if action == "milestones":
                    title = str(body.get("title") or "").strip()
                    if not title:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "title is required."})
                        return
                    ms = app.store.add_milestone(
                        office_id,
                        title,
                        kind=str(body.get("kind") or "future"),
                        status=str(body.get("status") or "planned"),
                        details=str(body.get("details") or ""),
                    )
                    self._send_json(HTTPStatus.CREATED, {"ok": True, "milestone": ms})
                    return

                if action == "prompt":
                    objective = str(body.get("objective") or "").strip()
                    if not objective:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "objective is required."})
                        return
                    try:
                        res = app.orchestrator.submit_prompt_async(
                            office_id=office_id,
                            objective=objective,
                            follow_up_to=str(body.get("follow_up_to") or "").strip(),
                            strategy=str(body.get("strategy") or "smart"),
                            mode=str(body.get("mode") or "read-only"),
                            effort=body.get("effort") or None,
                            model=body.get("model") or None,
                            task_type=body.get("task_type") or None,
                            allow_high_cost=body.get("allow_high_cost"),
                            timeout_s=int(body["timeout_s"]) if body.get("timeout_s") else None,
                            spawn_as_subagents=bool(body.get("spawn_as_subagents", False)),
                            callback_url=str(body.get("callback_url") or "").strip() or None,
                            callback_token=str(body.get("callback_token") or "").strip() or None,
                            thread_id=str(body.get("thread_id") or "general").strip() or "general",
                        )
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(HTTPStatus.ACCEPTED, {"ok": True, **res})
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Route not found: {path}"})

    return CritterHTTPHandler


class CritterHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR allows two servers to bind 127.0.0.1:7860 simultaneously (split-brain!).
    allow_reuse_address = os.name != "nt"


def create_server(host: str, port: int, app: CritterApp) -> ThreadingHTTPServer:
    return CritterHTTPServer((host, port), _make_handler(app))


def seed_default_offices(app: CritterApp) -> None:
    if app.store.list_offices():
        return
    default_projects = [
        ("CritterHQ", REPO_ROOT, "The cozy multi-agent office platform & Knowledge Graph"),
        ("JARVIS + Freefall", Path(r"E:\workspace\jarvis-freefall"), "Voice assistant & Freefall integration workspace"),
    ]
    for name, path, desc in default_projects:
        if path.is_dir():
            off = app.store.register_office(name, path, district="engineering", description=desc)
            app.orchestrator.ensure_indexed(off["office_id"])
            app.store.add_milestone(
                off["office_id"],
                "Expand single offices into full Agent City districts",
                kind="future",
                status="planned",
                details="City map supporting Engineering, Research, Personal, and 24/7 JARVIS Manager.",
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CritterHQ cozy visual agent office server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--db", default=str(REPO_ROOT / ".data" / "critter_hq.db"))
    args = parser.parse_args(argv)

    app = CritterApp(args.db)
    seed_default_offices(app)
    httpd = create_server(args.host, args.port, app)
    print(f"CritterHQ Office running at http://{args.host}:{args.port} (DB: {args.db})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
