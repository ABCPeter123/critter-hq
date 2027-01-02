"""Managed Local App Preview / Deploy Runner & Zero-Dependency Headless Chromium Visual QA.

Lets CritterHQ build, launch, health-check, screenshot, and cleanly stop any office's local web app
(Node/Vite/Express, Python web servers, static HTML) with zero popup windows on Windows.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _win_no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def _pick_free_port(preferred: int) -> int:
    if preferred and not _is_port_open(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _detect_node_port(workspace: Path, scripts: dict[str, Any]) -> int:
    """Scan common server/vite config files for an explicit default localhost port."""
    for rel in ("server/index.ts", "server/index.js", "src/server.ts", "server.js", "vite.config.ts", "vite.config.js"):
        fp = workspace / rel
        if not fp.is_file():
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")[:8000]
        except OSError:
            continue
        m = re.search(r"PORT\s*(?:\|\||\?\?)\s*['\"]?(\d{4,5})['\"]?", text)
        if m:
            return int(m.group(1))
        m2 = re.search(r"\bport\s*:\s*(\d{4,5})\b", text)
        if m2 and "proxy" not in text[max(0, m2.start() - 80) : m2.start()].lower():
            return int(m2.group(1))
    if "start" in scripts:
        return 3000
    return 5173


def detect_app_launch_spec(workspace: Path) -> dict[str, Any] | None:
    """Auto-detect how to build and launch a local web app inside `workspace`."""
    ws = workspace.resolve()
    pkg_json = ws / "package.json"
    if pkg_json.is_file():
        try:
            pkg = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            pkg = {}
        scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}
        npm = shutil.which("npm.cmd" if os.name == "nt" else "npm") or shutil.which("npm")
        if npm and (scripts.get("start") or scripts.get("dev")):
            default_port = _detect_node_port(ws, scripts)
            has_build_start = bool(scripts.get("build") and scripts.get("start"))
            return {
                "kind": "node",
                "npm": npm,
                "install_cmd": [npm, "install"] if not (ws / "node_modules").is_dir() else None,
                "build_cmd": [npm, "run", "build"] if has_build_start else None,
                "needs_build": has_build_start and not (ws / "dist").is_dir(),
                "start_cmd": [npm, "start"] if has_build_start else [npm, "run", "dev"],
                "default_port": default_port,
                "label": f"npm {'start' if has_build_start else 'run dev'}",
            }

    if (ws / "index.html").is_file() or (ws / "ui" / "index.html").is_file():
        serve_dir = ws if (ws / "index.html").is_file() else (ws / "ui")
        return {
            "kind": "static",
            "install_cmd": None,
            "build_cmd": None,
            "needs_build": False,
            "start_cmd": [sys.executable, "-B", "-m", "http.server", "{port}", "--bind", "127.0.0.1", "--directory", str(serve_dir)],
            "default_port": 8080,
            "label": "python -m http.server",
        }
    return None


def find_headless_browser() -> str | None:
    """Return path to installed Chrome or Edge binary for zero-dependency headless Visual QA."""
    candidates: list[str] = []
    if os.name == "nt":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env_key)
            if not base:
                continue
            candidates.append(str(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"))
            candidates.append(str(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
    else:
        for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def run_headless_browser_qa(url: str, out_dir: Path, *, timeout_s: int = 20) -> dict[str, Any]:
    """Verify HTTP 200, non-empty rendered DOM (catches blank React crashes), and capture a desktop PNG screenshot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    http_status = 0
    try:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            http_status = int(resp.status)
    except Exception as exc:
        return {
            "ok": False,
            "url": url,
            "http_status": http_status,
            "issues": [f"HTTP check failed: {exc}"],
            "screenshot_path": "",
        }
    if http_status < 200 or http_status >= 400:
        return {
            "ok": False,
            "url": url,
            "http_status": http_status,
            "issues": [f"Unexpected HTTP status {http_status}"],
            "screenshot_path": "",
        }

    browser = find_headless_browser()
    if not browser:
        return {
            "ok": True,
            "url": url,
            "http_status": http_status,
            "browser": "unavailable",
            "issues": [],
            "screenshot_path": "",
        }

    shot_path = out_dir / "preview_desktop.png"
    issues: list[str] = []
    dom_text_len = 0
    page_title = ""
    with tempfile.TemporaryDirectory(prefix="critter-qa-") as tmp_profile:
        base_flags = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--hide-scrollbars",
            f"--user-data-dir={tmp_profile}",
            "--timeout=6000",
            "--window-size=1440,900",
        ]
        try:
            dom_proc = subprocess.run(
                [*base_flags, "--dump-dom", url],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=timeout_s,
                creationflags=_win_no_window(),
            )
            dom = dom_proc.stdout or ""
            m_title = re.search(r"<title[^>]*>(.*?)</title>", dom, re.I | re.S)
            page_title = (m_title.group(1).strip() if m_title else "")[:120]
            if "vite-error-overlay" in dom.lower():
                issues.append("Vite build/runtime error overlay detected in rendered DOM.")
            body_m = re.search(r"<body[^>]*>(.*?)</body>", dom, re.I | re.S)
            body_html = body_m.group(1) if body_m else dom
            body_clean = re.sub(r"<script\b[^>]*>.*?</script>", "", body_html, flags=re.I | re.S)
            body_clean = re.sub(r"<style\b[^>]*>.*?</style>", "", body_clean, flags=re.I | re.S)
            body_text = re.sub(r"<[^>]+>", " ", body_clean)
            body_text = " ".join(body_text.split())
            dom_text_len = len(body_text)
            if re.search(r'<div\s+id=["\']root["\']\s*>\s*</div>', dom, re.I) and dom_text_len < 12:
                issues.append("Blank page detected: #root did not mount any visible content.")
        except Exception as exc:
            issues.append(f"Headless DOM inspection failed: {exc}")

        try:
            subprocess.run(
                [*base_flags, f"--screenshot={shot_path}", url],
                capture_output=True,
                timeout=timeout_s,
                creationflags=_win_no_window(),
            )
        except Exception:
            pass

    return {
        "ok": len(issues) == 0,
        "url": url,
        "http_status": http_status,
        "browser": Path(browser).name,
        "title": page_title,
        "dom_text_len": dom_text_len,
        "screenshot_path": str(shot_path) if shot_path.is_file() else "",
        "issues": issues,
    }


def _kill_process_tree(pid: int) -> None:
    if pid <= 0:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=6,
                creationflags=_win_no_window(),
            )
        else:
            os.kill(pid, 15)
    except Exception:
        pass


class AppPreviewManager:
    """Manages per-office local app deployments (build, start, HTTP readiness, Visual QA, clean stop)."""

    def __init__(self, preview_root: Path) -> None:
        self.preview_root = preview_root
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}

    def _is_alive(self, entry: dict[str, Any]) -> bool:
        proc = entry.get("proc")
        return proc is not None and proc.poll() is None

    def get_status(self, office_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._entries.get(office_id)
            if not entry:
                return {"ok": True, "running": False, "url": "", "port": 0, "pid": 0}
            alive = self._is_alive(entry)
            if not alive:
                self._entries.pop(office_id, None)
                return {"ok": True, "running": False, "url": "", "port": 0, "pid": 0}
            shot = str((entry.get("qa") or {}).get("screenshot_path") or "")
            return {
                "ok": True,
                "running": True,
                "url": entry["url"],
                "port": entry["port"],
                "pid": entry["pid"],
                "label": entry["label"],
                "started_at": entry["started_at"],
                "qa": entry.get("qa") or {},
                "screenshot_available": bool(shot and Path(shot).is_file()),
            }

    def get_screenshot_path(self, office_id: str) -> Path | None:
        with self._lock:
            entry = self._entries.get(office_id)
            shot = str((entry or {}).get("qa", {}).get("screenshot_path") or "")
            if shot and Path(shot).is_file():
                return Path(shot)
        fallback = self.preview_root / office_id / "preview_desktop.png"
        return fallback if fallback.is_file() else None

    def stop_preview(self, office_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._entries.pop(office_id, None)
        if not entry:
            return {"ok": True, "stopped": False}
        _kill_process_tree(int(entry.get("pid") or 0))
        log_fh = entry.get("log_fh")
        if log_fh:
            try:
                log_fh.close()
            except Exception:
                pass
        return {"ok": True, "stopped": True, "pid": int(entry.get("pid") or 0)}

    def stop_all(self) -> int:
        with self._lock:
            oids = list(self._entries.keys())
        for oid in oids:
            self.stop_preview(oid)
        return len(oids)

    def start_preview(
        self,
        office_id: str,
        workspace: Path,
        *,
        rebuild: bool = False,
        run_qa: bool = True,
        ready_timeout_s: float = 35.0,
    ) -> dict[str, Any]:
        spec = detect_app_launch_spec(workspace)
        if not spec:
            return {
                "ok": False,
                "running": False,
                "error": f"Could not detect a web app launch script in {workspace}.",
            }

        # Reuse existing healthy server if already running and rebuild wasn't requested
        existing = self.get_status(office_id)
        if existing.get("running") and not rebuild:
            if run_qa and existing.get("url"):
                qa = run_headless_browser_qa(existing["url"], self.preview_root / office_id)
                with self._lock:
                    if office_id in self._entries:
                        self._entries[office_id]["qa"] = qa
                existing["qa"] = qa
                existing["screenshot_available"] = bool(qa.get("screenshot_path"))
            return existing

        if existing.get("running"):
            self.stop_preview(office_id)

        out_dir = self.preview_root / office_id
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "preview_server.log"

        # Step 1: Install dependencies if missing
        if spec.get("install_cmd"):
            inst = subprocess.run(
                spec["install_cmd"],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=180,
                creationflags=_win_no_window(),
            )
            if inst.returncode != 0:
                return {
                    "ok": False,
                    "running": False,
                    "error": f"Dependency install failed: {(inst.stderr or inst.stdout)[-800:]}",
                }

        # Step 2: Build production bundle if needed or requested
        if spec.get("build_cmd") and (rebuild or spec.get("needs_build")):
            bld = subprocess.run(
                spec["build_cmd"],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=180,
                creationflags=_win_no_window(),
            )
            if bld.returncode != 0:
                return {
                    "ok": False,
                    "running": False,
                    "error": f"Build failed: {(bld.stderr or bld.stdout)[-1000:]}",
                }

        port = _pick_free_port(int(spec["default_port"]))
        cmd = [str(part).replace("{port}", str(port)) for part in spec["start_cmd"]]
        env = dict(os.environ)
        env["PORT"] = str(port)
        env["HOST"] = "127.0.0.1"
        env["BROWSER"] = "none"

        log_fh = log_path.open("w", encoding="utf-8", errors="ignore")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(workspace),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=_win_no_window(),
            )
        except Exception as exc:
            log_fh.close()
            return {"ok": False, "running": False, "error": f"Failed to launch server: {exc}"}

        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + ready_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if 200 <= int(resp.status) < 400:
                        ready = True
                        break
            except Exception:
                # Also check if Vite picked its own default port from log output
                try:
                    log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
                    m_url = re.search(r"http://(?:127\.0\.0\.1|localhost):(\d{4,5})", log_txt)
                    if m_url and int(m_url.group(1)) != port:
                        alt_port = int(m_url.group(1))
                        alt_url = f"http://127.0.0.1:{alt_port}"
                        with urllib.request.urlopen(alt_url, timeout=1.0) as resp2:
                            if 200 <= int(resp2.status) < 400:
                                port = alt_port
                                url = alt_url
                                ready = True
                                break
                except Exception:
                    pass
            time.sleep(0.35)

        if not ready:
            _kill_process_tree(proc.pid)
            try:
                log_fh.close()
            except Exception:
                pass
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1200:]
            except OSError:
                pass
            return {
                "ok": False,
                "running": False,
                "error": f"Local app did not respond on {url} within {int(ready_timeout_s)}s.\n{tail}".strip(),
            }

        qa = run_headless_browser_qa(url, out_dir) if run_qa else {"ok": True, "url": url, "http_status": 200, "issues": []}
        entry = {
            "proc": proc,
            "pid": proc.pid,
            "port": port,
            "url": url,
            "label": spec["label"],
            "started_at": time.time(),
            "log_fh": log_fh,
            "log_path": str(log_path),
            "qa": qa,
        }
        with self._lock:
            self._entries[office_id] = entry

        return {
            "ok": True,
            "running": True,
            "url": url,
            "port": port,
            "pid": proc.pid,
            "label": spec["label"],
            "qa": qa,
            "screenshot_available": bool(qa.get("screenshot_path")),
        }
