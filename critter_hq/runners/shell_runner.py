"""Direct per-office PowerShell session runner with persistent CWD, cancellation, and history."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PWD_MARKER = "__CRITTERHQ_PWD__:"


@dataclass
class ShellResult:
    ok: bool
    command: str
    cwd: str
    exit_code: int
    duration_s: float
    stdout: str
    stderr: str
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OfficeShellManager:
    """Maintains per-office persistent working directories and runs PowerShell commands cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cwds: dict[str, Path] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._active_procs: dict[str, subprocess.Popen[str]] = {}

    def get_cwd(self, office_id: str, default_path: str | Path) -> Path:
        with self._lock:
            cur = self._cwds.get(office_id)
            if cur and cur.is_dir():
                return cur
            resolved = Path(default_path).resolve()
            self._cwds[office_id] = resolved
            return resolved

    def get_history(self, office_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history.get(office_id, [])[-limit:])

    def clear_history(self, office_id: str) -> None:
        with self._lock:
            self._history[office_id] = []

    def stop_active(self, office_id: str) -> bool:
        with self._lock:
            proc = self._active_procs.get(office_id)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                return True
            except Exception:
                return False
        return False

    def execute(
        self,
        office_id: str,
        command: str,
        *,
        default_cwd: str | Path,
        timeout_s: int = 60,
    ) -> ShellResult:
        cmd_text = command.strip()
        cwd = self.get_cwd(office_id, default_cwd)
        if not cmd_text:
            return ShellResult(ok=False, command="", cwd=str(cwd), exit_code=1, duration_s=0.0, stdout="", stderr="Command is empty.")

        t0 = time.monotonic()
        if sys.platform == "win32":
            wrapped = (
                f"$ErrorActionPreference = 'Continue'\n"
                f"{cmd_text}\n"
                f"$__ec = if ($null -ne $LASTEXITCODE) {{ $LASTEXITCODE }} elseif ($?) {{ 0 }} else {{ 1 }}\n"
                f"Write-Output ('{PWD_MARKER}' + (Get-Location).Path)\n"
                f"exit $__ec\n"
            )
            argv = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", wrapped]
        else:
            wrapped = f"{cmd_text}; __ec=$?; printf '\\n{PWD_MARKER}%s\\n' \"$PWD\"; exit $__ec"
            argv = ["/bin/sh", "-c", wrapped]

        env = os.environ.copy()
        timed_out = False
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        with self._lock:
            self._active_procs[office_id] = proc
        try:
            try:
                out_raw, err_raw = proc.communicate(timeout=timeout_s)
                exit_code = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                out_raw, err_raw = proc.communicate()
                exit_code = 124
        finally:
            with self._lock:
                if self._active_procs.get(office_id) is proc:
                    self._active_procs.pop(office_id, None)

        # Extract updated CWD marker from stdout so `cd` / `Set-Location` persists across turns!
        out_lines = (out_raw or "").splitlines()
        new_cwd = cwd
        cleaned_lines: list[str] = []
        for ln in out_lines:
            if ln.startswith(PWD_MARKER):
                cand = Path(ln[len(PWD_MARKER):].strip())
                if cand.is_dir():
                    new_cwd = cand.resolve()
            else:
                cleaned_lines.append(ln)

        with self._lock:
            self._cwds[office_id] = new_cwd

        stdout_clean = "\n".join(cleaned_lines).strip()
        stderr_clean = (err_raw or "").strip()
        if timed_out:
            stderr_clean = (stderr_clean + f"\nTimed out after {timeout_s}s.").strip()

        res = ShellResult(
            ok=(exit_code == 0 and not timed_out),
            command=cmd_text,
            cwd=str(new_cwd),
            exit_code=exit_code,
            duration_s=round(time.monotonic() - t0, 2),
            stdout=stdout_clean[:16000],
            stderr=stderr_clean[:8000],
            timed_out=timed_out,
        )
        with self._lock:
            hist = self._history.setdefault(office_id, [])
            hist.append(res.to_dict())
            if len(hist) > 40:
                del hist[:-40]
        return res
