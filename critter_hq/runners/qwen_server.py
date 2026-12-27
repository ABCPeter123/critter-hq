"""Direct lifecycle control (status, start, stop, restart) for the shared local Qwen server."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from critter_hq.core.policy import DEFAULT_QWEN_BASE_URL
from critter_hq.runners.cli_runner import SANDBOX_LAUNCHER, check_qwen_server, get_live_qwen_ctx


def _find_python313() -> str | None:
    win_py = Path(os.environ.get("USERPROFILE", "")) / "AppData" / "Local" / "Programs" / "Python" / "Python313" / "python.exe"
    if win_py.is_file():
        return str(win_py)
    return shutil.which("python") or sys.executable


def _find_qwen_server_pids() -> list[int]:
    """Find PIDs belonging specifically to the local port-8081 llama-server or start_shared_qwen.py."""
    if sys.platform != "win32":
        return []
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { "
        "($_.Name -eq 'llama-server.exe' -and $_.CommandLine -match '--port\\s+8081') -or "
        "($_.Name -match '^python' -and $_.CommandLine -match 'start_shared_qwen\\.py') "
        "} | Select-Object -ExpandProperty ProcessId"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        pids: list[int] = []
        for ln in (proc.stdout or "").splitlines():
            ln = ln.strip()
            if ln.isdigit():
                pids.append(int(ln))
        return pids
    except Exception:
        return []


def qwen_server_status(base_url: str = DEFAULT_QWEN_BASE_URL) -> dict[str, Any]:
    probe = check_qwen_server(base_url)
    launcher_ok = SANDBOX_LAUNCHER.is_file()
    pids = _find_qwen_server_pids() if (probe.get("reachable") or launcher_ok) else []
    n_ctx = get_live_qwen_ctx(base_url) if probe.get("reachable") else None
    return {
        "ok": True,
        "reachable": bool(probe.get("reachable")),
        "status_code": probe.get("status"),
        "models": probe.get("models", []),
        "n_ctx": n_ctx,
        "pids": pids,
        "launcher_available": launcher_ok,
        "launcher_path": str(SANDBOX_LAUNCHER),
        "base_url": base_url,
    }


def stop_qwen_server(base_url: str = DEFAULT_QWEN_BASE_URL, wait_s: float = 8.0) -> dict[str, Any]:
    pids = _find_qwen_server_pids()
    stopped: list[int] = []
    for pid in pids:
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                os.kill(pid, 15)
            stopped.append(pid)
        except Exception:
            continue

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not check_qwen_server(base_url).get("reachable"):
            break
        time.sleep(0.4)

    st = qwen_server_status(base_url)
    st["action"] = "stop"
    st["stopped_pids"] = stopped
    st["ok"] = not st["reachable"]
    return st


def start_qwen_server(base_url: str = DEFAULT_QWEN_BASE_URL, wait_s: float = 30.0) -> dict[str, Any]:
    existing = qwen_server_status(base_url)
    if existing["reachable"]:
        existing["action"] = "start"
        existing["already_running"] = True
        return existing

    if not SANDBOX_LAUNCHER.is_file():
        return {"ok": False, "action": "start", "error": f"Shared Qwen launcher not found at {SANDBOX_LAUNCHER}"}
    py_exe = _find_python313()
    if not py_exe:
        return {"ok": False, "action": "start", "error": "Python executable not found."}

    # Avoid spawning duplicate launcher if one is already booting!
    if not _find_qwen_server_pids():
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            [py_exe, "-B", str(SANDBOX_LAUNCHER)],
            cwd=str(SANDBOX_LAUNCHER.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(1.0)
        if check_qwen_server(base_url).get("reachable"):
            st = qwen_server_status(base_url)
            st["action"] = "start"
            st["already_running"] = False
            return st

    st = qwen_server_status(base_url)
    st["action"] = "start"
    st["ok"] = False
    st["error"] = f"Qwen server did not become reachable within {int(wait_s)}s."
    return st


def restart_qwen_server(base_url: str = DEFAULT_QWEN_BASE_URL, wait_s: float = 35.0) -> dict[str, Any]:
    stop_res = stop_qwen_server(base_url, wait_s=8.0)
    time.sleep(0.6)
    start_res = start_qwen_server(base_url, wait_s=wait_s)
    start_res["action"] = "restart"
    start_res["stopped_pids"] = stop_res.get("stopped_pids", [])
    return start_res
