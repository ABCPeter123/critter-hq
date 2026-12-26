"""100% hands-free headless CLI runners for Qwen (local), Codex, and Gemini (agy)."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from critter_hq.core.policy import (
    DEFAULT_CODEX_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_QWEN_BASE_URL,
    DEFAULT_QWEN_MODEL,
    VALID_MODES,
    normalize_agent,
    redact_secrets,
    validate_cost_policy,
)

SANDBOX_LAUNCHER = Path(r"E:\workspace\orca-qwen-sandbox\start_shared_qwen.py")


@dataclass
class RunResult:
    ok: bool
    agent: str
    model: str
    effort: str
    exit_code: int
    duration_s: float
    output: str
    stderr_tail: str = ""
    timed_out: bool = False


class AgentRunner(Protocol):
    def execute(
        self,
        *,
        agent: str,
        prompt: str,
        cwd: Path,
        mode: str = "read-only",
        model: str | None = None,
        effort: str = "low",
        timeout_s: int = 180,
        allow_high_cost: bool = False,
    ) -> RunResult: ...


def resolve_executable(agent: str) -> list[str]:
    norm = normalize_agent(agent)
    if norm == "qwen":
        cmd = shutil.which("qwen.cmd") or shutil.which("qwen")
        if not cmd:
            raise FileNotFoundError("qwen CLI not found on PATH.")
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd] if cmd.lower().endswith(".ps1") else [cmd]
    if norm == "codex":
        cmd = shutil.which("codex.cmd") or shutil.which("codex")
        if not cmd:
            raise FileNotFoundError("codex CLI not found on PATH.")
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd] if cmd.lower().endswith(".ps1") else [cmd]
    if norm == "gemini":
        cmd = shutil.which("agy.exe") or shutil.which("agy")
        if not cmd:
            fallback = Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin" / "agy.exe"
            if fallback.is_file():
                cmd = str(fallback)
        if not cmd:
            raise FileNotFoundError("agy CLI not found on PATH or %LOCALAPPDATA%\\agy\\bin\\agy.exe.")
        return [cmd]
    raise ValueError(f"Unsupported runnable agent: {norm}")


def resolve_qwen_api_key() -> str:
    for var in ("QWEN_LOCAL_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if SANDBOX_LAUNCHER.is_file():
        text = SANDBOX_LAUNCHER.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r'^\s*API_KEY\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
        if match:
            return match.group(1)
    return "local-agent"


@contextlib.contextmanager
def qwen_slot_lock(timeout_s: float = 180.0):
    lock_path = Path(tempfile.gettempdir()) / "critter-hq-qwen-slot.lock"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n{time.time()}\n".encode("ascii"))
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > 1200:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for local Qwen GPU slot lock: {lock_path}")
            time.sleep(0.4)
    try:
        yield
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _extract_json_text(data: Any) -> str:
    if isinstance(data, dict):
        for key in ("result", "response", "text", "output", "message", "content"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                nested = _extract_json_text(val)
                if nested:
                    return nested
    if isinstance(data, list):
        for item in reversed(data):
            if isinstance(item, dict):
                if item.get("type") == "result" and isinstance(item.get("result"), str) and item["result"].strip():
                    return item["result"].strip()
                if item.get("type") == "assistant" and isinstance(item.get("message"), dict):
                    content = item["message"].get("content")
                    if isinstance(content, list):
                        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                        joined = "\n".join(p.strip() for p in parts if p.strip()).strip()
                        if joined:
                            return joined
    return ""


def parse_cli_output(agent: str, stdout: str, codex_output_file: Path | None = None) -> str:
    if agent == "codex" and codex_output_file and codex_output_file.is_file():
        content = codex_output_file.read_text(encoding="utf-8", errors="replace").strip()
        if content:
            return content
    raw = stdout.strip()
    if not raw:
        return ""
    for cand in (raw, raw[raw.find("{"):] if "{" in raw else "", raw[raw.find("["):] if "[" in raw else ""):
        if not cand:
            continue
        try:
            extracted = _extract_json_text(json.loads(cand))
            if extracted:
                return extracted
        except json.JSONDecodeError:
            continue
    return raw


def check_qwen_server(base_url: str = DEFAULT_QWEN_BASE_URL) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {resolve_qwen_api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return {"reachable": True, "status": resp.status, "models": [m.get("id") for m in body.get("data", []) if isinstance(m, dict)]}
    except urllib.error.HTTPError as exc:
        return {"reachable": True, "status": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}


def doctor_status() -> dict[str, Any]:
    clis: dict[str, Any] = {}
    for agent in ("qwen", "codex", "gemini"):
        try:
            clis[agent] = {"available": True, "command": resolve_executable(agent)}
        except FileNotFoundError as exc:
            clis[agent] = {"available": False, "error": str(exc)}
    qwen_srv = check_qwen_server()
    return {
        "ok": all(v["available"] for v in clis.values()) and bool(qwen_srv.get("reachable")),
        "clis": clis,
        "qwen_server": qwen_srv,
    }


class HeadlessCLIRunner:
    """Executes qwen, codex, or gemini non-interactively with cost guardrails and secret redaction."""

    def execute(
        self,
        *,
        agent: str,
        prompt: str,
        cwd: Path,
        mode: str = "read-only",
        model: str | None = None,
        effort: str = "low",
        timeout_s: int = 180,
        allow_high_cost: bool = False,
    ) -> RunResult:
        norm = normalize_agent(agent)
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}")
        validate_cost_policy(norm, effort, allow_high_cost)

        t0 = time.monotonic()
        prefix = resolve_executable(norm)
        env = os.environ.copy()
        secrets_to_hide: list[str] = []
        tmp = tempfile.TemporaryDirectory(prefix="critter-hq-run-")
        codex_out: Path | None = None

        try:
            if norm == "qwen":
                eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
                base_url = os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL
                key = resolve_qwen_api_key()
                secrets_to_hide.append(key)
                approval = {"read-only": "plan", "edit": "auto-edit", "full": "yolo"}[mode]
                argv = [
                    *prefix,
                    "-m", eff_model,
                    "--auth-type", "openai",
                    "--openai-base-url", base_url,
                    "--openai-api-key", key,
                    "--approval-mode", approval,
                    "-o", "json",
                    prompt,
                ]
                env["OPENAI_BASE_URL"] = base_url
                env["OPENAI_API_KEY"] = key
            elif norm == "codex":
                eff_model = model or DEFAULT_CODEX_MODEL
                codex_out = Path(tmp.name) / "last_msg.txt"
                sandbox = "read-only" if mode == "read-only" else "workspace-write"
                argv = [
                    *prefix, "exec",
                    "-C", str(cwd),
                    "-m", eff_model,
                    "--effort", effort,
                    "-s", sandbox,
                    "--skip-git-repo-check",
                    "-o", str(codex_out),
                    prompt,
                ]
            elif norm == "gemini":
                eff_model = model or DEFAULT_GEMINI_MODEL
                agy_mode = {"read-only": "plan", "edit": "accept-edits", "full": "auto"}[mode]
                argv = [
                    *prefix,
                    "--model", eff_model,
                    "--effort", effort,
                    "--mode", agy_mode,
                    "--output-format", "json",
                    "--disable-slash-commands",
                    "--print", prompt,
                ]
            else:
                raise ValueError(f"Unsupported runner agent: {norm}")

            lock_ctx = qwen_slot_lock(timeout_s=float(timeout_s)) if norm == "qwen" else contextlib.nullcontext()
            timed_out = False
            with lock_ctx:
                try:
                    proc = subprocess.run(
                        argv,
                        cwd=str(cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_s,
                        stdin=subprocess.DEVNULL,
                    )
                    code, stdout, stderr = proc.returncode, proc.stdout or "", proc.stderr or ""
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    code = 124
                    stdout = exc.stdout if isinstance(exc.stdout, str) else ""
                    stderr = (exc.stderr if isinstance(exc.stderr, str) else "") + f"\nTimed out after {timeout_s}s."

            parsed = redact_secrets(parse_cli_output(norm, stdout, codex_output_file=codex_out), secrets_to_hide)
            stderr_clean = redact_secrets(stderr, secrets_to_hide)
            stderr_tail = "\n".join(stderr_clean.strip().splitlines()[-10:])
            return RunResult(
                ok=(code == 0 and not timed_out and bool(parsed)),
                agent=norm,
                model=eff_model,
                effort="local" if norm == "qwen" else effort,
                exit_code=code,
                duration_s=round(time.monotonic() - t0, 2),
                output=parsed,
                stderr_tail=stderr_tail,
                timed_out=timed_out,
            )
        finally:
            tmp.cleanup()
