"""100% hands-free streaming headless CLI runners for Qwen (local), Codex, and Gemini (agy).

Key reliability invariants (Lauren Tan Tier-2 deterministic fixes):
- Never pass multiline prompts through Windows .cmd batch wrappers (cmd.exe truncates at \\n).
  Qwen resolves directly to node.exe + cli-entry.js and receives prompts via stdin with --bare -o stream-json.
  Codex receives prompts via stdin (`codex exec ... --json -`).
- Streams stdout line-by-line via subprocess.Popen so live tool calls, thoughts, and elapsed heartbeats
  update the CritterHQ Office UI and Groupchat in real time.
- Writes full redacted diagnostic JSON logs on SSD for every single dispatch.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from critter_hq.core.policy import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_QWEN_BASE_URL,
    DEFAULT_QWEN_MODEL,
    VALID_MODES,
    normalize_agent,
    redact_secrets,
    validate_cost_policy,
)
from critter_hq.runners.qwen_native import assess_progress_with_qwen, execute_native_qwen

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
    log_path: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    stream_events: list[dict[str, Any]] = field(default_factory=list)


ProgressCallback = Callable[[dict[str, Any]], None]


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
        on_progress: ProgressCallback | None = None,
        log_dir: Path | None = None,
        dispatch_id: str = "",
        cancel_event: threading.Event | None = None,
        extra_folders: list[str] | None = None,
    ) -> RunResult: ...


def resolve_executable(agent: str) -> list[str]:
    """Resolve direct executable argv prefix, bypassing Windows .cmd wrappers for qwen when possible."""
    norm = normalize_agent(agent)
    if norm == "qwen":
        node_exe = shutil.which("node.exe") or shutil.which("node")
        appdata = os.environ.get("APPDATA", "")
        if node_exe and appdata:
            direct_entry = Path(appdata) / "npm" / "node_modules" / "@qwen-code" / "qwen-code" / "cli-entry.js"
            if direct_entry.is_file():
                return [node_exe, str(direct_entry)]
        cmd = shutil.which("qwen.cmd") or shutil.which("qwen")
        if not cmd:
            raise FileNotFoundError("qwen CLI not found on PATH.")
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd] if cmd.lower().endswith(".ps1") else [cmd]

    if norm == "codex":
        cmd = shutil.which("codex.cmd") or shutil.which("codex")
        if not cmd:
            raise FileNotFoundError("codex CLI not found on PATH.")
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd] if cmd.lower().endswith(".ps1") else [cmd]

    if norm in ("gemini", "claude"):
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


_QWEN_EXCLUDED_BLOAT_TOOLS = (
    "get_goal", "update_goal", "notebook_edit",
    "cron_create", "cron_list", "cron_delete",
    "read_mcp_resource", "list_agents", "skill",
    "report_findings", "record_artifact", "task_stop",
    "send_message", "search_memory", "manage_memory",
    "enter_worktree", "exit_worktree", "zoom_image",
    "web_fetch", "prune_tool_result", "tool_search",
    "tool_call", "agent", "loop_wakeup",
)


def build_headless_invocation(
    *,
    agent: str,
    prompt: str,
    cwd: Path,
    mode: str = "read-only",
    model: str | None = None,
    effort: str = "low",
    codex_output_file: Path | None = None,
    extra_folders: list[str] | None = None,
) -> tuple[list[str], str | None, dict[str, str], str, list[str]]:
    """Return (argv, stdin_text, env_overrides, effective_model, secrets_to_hide).

    Multiline prompts for qwen and codex ALWAYS travel via stdin so Windows .cmd/argv
    parsing can never truncate prompts at the first newline.
    """
    norm = normalize_agent(agent)
    prefix = resolve_executable(norm)
    env_overrides: dict[str, str] = {}
    secrets_to_hide: list[str] = []

    if norm == "qwen":
        eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
        base_url = os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL
        key = resolve_qwen_api_key()
        secrets_to_hide.append(key)
        # Headless non-interactive runs cannot answer interactive permission prompts:
        # - read-only uses plan mode + excludes write/shell tools so the model never loops on blocked tools.
        # - edit/full uses yolo mode with --safe-mode (restoring glob/grep_search/write_file stripped by --bare).
        approval = "plan" if mode == "read-only" else "yolo"
        excluded = list(_QWEN_EXCLUDED_BLOAT_TOOLS)
        if mode == "read-only":
            excluded.extend(["edit", "write_file", "run_shell_command"])
        argv = [
            *prefix,
            "--safe-mode",
            "-m", eff_model,
            "--auth-type", "openai",
            "--openai-base-url", base_url,
            "--openai-api-key", key,
            "--approval-mode", approval,
            "--exclude-tools", *excluded,
            "-o", "stream-json",
        ]
        env_overrides["OPENAI_BASE_URL"] = base_url
        env_overrides["OPENAI_API_KEY"] = key
        return argv, prompt, env_overrides, eff_model, secrets_to_hide

    if norm == "codex":
        eff_model = model or DEFAULT_CODEX_MODEL
        sandbox = "read-only" if mode == "read-only" else "workspace-write"
        argv = [
            *prefix, "exec",
            "-C", str(cwd),
            "-m", eff_model,
            "--effort", effort,
            "-s", sandbox,
            "-c", 'approval_policy="never"',
            "--skip-git-repo-check",
            "--json",
        ]
        for img_path in extract_attached_image_paths(prompt):
            argv.extend(["-i", str(img_path)])
        for folder in (extra_folders or []):
            if folder and Path(folder).is_dir():
                argv.extend(["--add-dir", str(Path(folder).resolve())])
        if codex_output_file is not None:
            argv.extend(["-o", str(codex_output_file)])
        argv.append("-")  # Read full multiline prompt cleanly from stdin!
        return argv, prompt, env_overrides, eff_model, secrets_to_hide

    if norm in ("gemini", "claude"):
        if norm == "claude":
            base_mod = (model or DEFAULT_CLAUDE_MODEL).strip()
            # agy exposes Claude models with effort suffix (e.g. claude-sonnet-5-5-low / -medium / -high)
            eff_model = base_mod if base_mod.endswith(("-low", "-medium", "-high")) else f"{base_mod}-{effort}"
        else:
            eff_model = model or DEFAULT_GEMINI_MODEL
        # Note: agy ignores `--mode plan` when `--disable-slash-commands` is set, and in headless `--print` mode
        # auto-denies `read_file` outside the workspace unless `--dangerously-skip-permissions` is passed.
        eff_args = [] if norm == "claude" else ["--effort", effort]
        attached_imgs = extract_attached_image_paths(prompt)
        img_hint = (
            "[ATTACHED IMAGE(S): " + ", ".join(str(p) for p in attached_imgs) +
            " — Call view_file on the attached image path(s) FIRST to visually inspect them before answering or editing.]\n\n"
            if attached_imgs
            else ""
        )
        if mode == "read-only":
            guarded_prompt = (
                "[READ-ONLY MODE: Use built-in file tools (view_file, grep_search, find_by_name, list_dir) and web tools "
                "(search_web, read_url_content) when external docs/GitHub research helps. NEVER call run_command or write/edit tools.]\n\n"
                + img_hint + prompt
            )
            argv = [
                *prefix,
                "--model", eff_model,
                *eff_args,
                "--dangerously-skip-permissions",
                "--output-format", "stream-json",
                "--disable-slash-commands",
                "--print", guarded_prompt,
            ]
        else:
            agy_mode = "accept-edits" if mode == "edit" else "auto"
            guarded_prompt = (
                "[EDIT MODE: Use view_file, list_dir, find_by_name, grep_search, search_web, read_url_content, "
                "replace_file_content, multi_replace_file_content, write_to_file. "
                "You may use quick read-only run_command ONLY to inspect external logs/directories (e.g. Get-ChildItem); "
                "do NOT run slow full test suites (verification tests run in the dedicated Test stage).]\n\n"
                + img_hint + prompt
                if mode == "edit"
                else (img_hint + prompt)
            )
            argv = [
                *prefix,
                "--model", eff_model,
                *eff_args,
                "--mode", agy_mode,
                "--dangerously-skip-permissions",
                "--output-format", "stream-json",
                "--disable-slash-commands",
                "--print", guarded_prompt,
            ]
        return argv, None, env_overrides, eff_model, secrets_to_hide

    raise ValueError(f"Unsupported runner agent: {norm}")


_ATTACHED_IMG_RE = re.compile(r"\[Attached image:\s*([^\]]+?)\]", re.IGNORECASE)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def extract_attached_image_paths(prompt: str, max_images: int = 4) -> list[Path]:
    """Extract existing local image file paths referenced by `[Attached image: ...]` markers."""
    found: list[Path] = []
    seen: set[str] = set()
    for m in _ATTACHED_IMG_RE.finditer(prompt or ""):
        raw = m.group(1).strip().strip('"').strip("'")
        if not raw:
            continue
        p = Path(raw)
        key = str(p).lower()
        if key in seen or p.suffix.lower() not in _IMAGE_EXTS or not p.is_file():
            continue
        seen.add(key)
        found.append(p)
        if len(found) >= max_images:
            break
    return found


def _is_pid_alive(pid: int) -> bool:
    """Return True if process `pid` is currently alive (Windows + POSIX safe, stdlib-only)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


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
            stale = False
            try:
                raw = lock_path.read_text(encoding="ascii", errors="ignore").splitlines()
                owner_pid = int(raw[0].strip()) if raw and raw[0].strip().isdigit() else 0
                if owner_pid > 0 and not _is_pid_alive(owner_pid):
                    stale = True
                elif time.time() - lock_path.stat().st_mtime > 1200:
                    stale = True
            except OSError:
                stale = True
            if stale:
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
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


def _kill_process_tree(pid: int) -> None:
    """Force-kill a subprocess and ALL its descendants (fixes Windows .cmd -> node -> codex zombies!)."""
    if pid <= 0:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _extract_stream_progress(obj: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, int, int]:
    """Parse one NDJSON event line from qwen / codex / agy into (progress_event, final_text, in_tok, out_tok)."""
    etype = str(obj.get("type") or "")
    agy_ev = str(obj.get("event") or "")
    in_tok = 0
    out_tok = 0

    usage = obj.get("usage")
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)

    # Antigravity / Gemini (`agy --output-format stream-json`) schema
    if agy_ev == "init" and isinstance(obj.get("init"), dict):
        return {"kind": "init", "summary": f"Session ready ({obj['init'].get('model') or 'gemini'})"}, None, in_tok, out_tok

    if agy_ev == "result" and isinstance(obj.get("result"), dict):
        res_obj = obj["result"]
        if isinstance(res_obj.get("usage"), dict):
            in_tok = max(in_tok, int(res_obj["usage"].get("input_tokens") or 0))
            out_tok = max(out_tok, int(res_obj["usage"].get("output_tokens") or 0))
        res_txt = res_obj.get("response")
        if isinstance(res_txt, str) and res_txt.strip():
            return {"kind": "result", "summary": "Finished response!"}, res_txt.strip(), in_tok, out_tok
        return {"kind": "result", "summary": f"Finished ({res_obj.get('status') or 'done'})"}, None, in_tok, out_tok

    if agy_ev == "step_update" and isinstance(obj.get("step_update"), dict):
        su = obj["step_update"]
        if isinstance(su.get("usage"), dict):
            in_tok = max(in_tok, int(su["usage"].get("input_tokens") or 0))
            out_tok = max(out_tok, int(su["usage"].get("output_tokens") or 0))
        stype = str(su.get("step_type") or "")
        if stype == "tool_call" and su.get("state") == "ACTIVE":
            tname = str(su.get("tool_name") or su.get("name") or "tool")
            return {"kind": "tool", "tool": tname, "target": "", "summary": f"Using {tname}"}, None, in_tok, out_tok
        return None, None, in_tok, out_tok

    if etype == "system" and obj.get("subtype") == "init":
        return {"kind": "init", "summary": f"Session ready ({obj.get('model') or 'agent'})"}, None, in_tok, out_tok

    # Codex (`codex exec --json`) event schema
    if etype == "turn.completed":
        return {"kind": "result", "summary": "Finished response!"}, None, in_tok, out_tok
    if etype == "item.completed" and isinstance(obj.get("item"), dict):
        it_obj = obj["item"]
        it_type = str(it_obj.get("type") or "")
        if it_type == "agent_message" and isinstance(it_obj.get("text"), str) and it_obj["text"].strip():
            return {"kind": "text", "summary": "Writing reply..."}, it_obj["text"].strip(), in_tok, out_tok
        if it_type == "command_execution":
            cmd_txt = str(it_obj.get("command") or "")[:48]
            return {"kind": "tool", "tool": "shell", "target": cmd_txt, "summary": f"Ran {cmd_txt}"}, None, in_tok, out_tok
        if it_type == "tool_call":
            tname = str(it_obj.get("tool") or "tool")
            return {"kind": "tool", "tool": tname, "target": "", "summary": f"Using {tname}"}, None, in_tok, out_tok

    if etype == "result":
        res_text = obj.get("result")
        if isinstance(res_text, str) and res_text.strip():
            return {"kind": "result", "summary": "Finished response!"}, res_text.strip(), in_tok, out_tok

    if etype == "assistant" and isinstance(obj.get("message"), dict):
        msg = obj["message"]
        if isinstance(msg.get("usage"), dict):
            in_tok = max(in_tok, int(msg["usage"].get("input_tokens") or 0))
            out_tok = max(out_tok, int(msg["usage"].get("output_tokens") or 0))
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "tool_use":
                    tname = str(part.get("name") or "tool")
                    tinput = part.get("input") or {}
                    target = ""
                    if isinstance(tinput, dict):
                        target = str(tinput.get("file_path") or tinput.get("path") or tinput.get("command") or tinput.get("pattern") or "")[:48]
                    return {"kind": "tool", "tool": tname, "target": target, "summary": f"Using {tname}{': ' + target if target else ''}"}, None, in_tok, out_tok
                if ptype == "thinking" and isinstance(part.get("thinking"), str) and part["thinking"].strip():
                    snippet = part["thinking"].strip().splitlines()[0][:70]
                    return {"kind": "thinking", "summary": f"Thinking: {snippet}"}, None, in_tok, out_tok
                if ptype == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                    return {"kind": "text", "summary": "Writing reply..."}, part["text"].strip(), in_tok, out_tok

    # Generic / agy / codex JSONL event shapes
    for key in ("result", "response", "final_response", "text"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return {"kind": "text", "summary": "Drafting response..."}, val.strip(), in_tok, out_tok

    return None, None, in_tok, out_tok


NOISE_STDERR_PREFIXES = (
    "Warning: Node.js 24.13.0",
    "INFO: Could not find files for the given pattern(s).",
    "⚠ SAFE MODE — all customizations disabled",
    "Warning: running headless with --yolo",
)


def clean_stderr_lines(lines: list[str]) -> str:
    """Strip known harmless Node/Windows CLI noise so real errors are never buried."""
    kept = [ln for ln in lines if ln.strip() and not any(ln.strip().startswith(p) for p in NOISE_STDERR_PREFIXES)]
    return "\n".join(kept)


def ensure_qwen_server_ready(base_url: str = DEFAULT_QWEN_BASE_URL, wait_s: float = 25.0) -> tuple[bool, str]:
    """Verify 127.0.0.1:8081 is reachable; if down and sandbox launcher exists, start one shared server safely."""
    status = check_qwen_server(base_url)
    if status.get("reachable"):
        return True, "online"

    if not SANDBOX_LAUNCHER.is_file():
        return False, f"Local Qwen server at {base_url} is offline ({status.get('error', 'connection refused')})."

    # Start the single shared Qwen launcher cleanly in a detached background process
    py_exe = shutil.which("python")
    win_py = Path(os.environ.get("USERPROFILE", "")) / "AppData" / "Local" / "Programs" / "Python" / "Python313" / "python.exe"
    if win_py.is_file():
        py_exe = str(win_py)
    if not py_exe:
        return False, f"Local Qwen server at {base_url} is offline and Python was not found to start it."

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            [py_exe, "-B", str(SANDBOX_LAUNCHER)],
            cwd=str(SANDBOX_LAUNCHER.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except Exception as exc:
        return False, f"Local Qwen server is offline and auto-start failed: {exc}"

    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        time.sleep(1.0)
        if check_qwen_server(base_url).get("reachable"):
            return True, "auto-started"
    return False, f"Local Qwen server at {base_url} did not become ready within {int(wait_s)}s."


def check_qwen_server(base_url: str = DEFAULT_QWEN_BASE_URL) -> dict[str, Any]:
    root = base_url.rstrip("/")
    health_root = root[:-3] if root.endswith("/v1") else root
    headers = {"Authorization": f"Bearer {resolve_qwen_api_key()}"}
    # Check /health first so HTTP 503 ("Loading model") is NEVER treated as ready!
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{health_root}/health", headers=headers), timeout=2.0):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return {"reachable": False, "loading": True, "status": 503, "error": "Loading model..."}
    except Exception:
        pass

    url = root + "/models"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return {"reachable": True, "status": resp.status, "models": [m.get("id") for m in body.get("data", []) if isinstance(m, dict)]}
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return {"reachable": False, "loading": True, "status": 503, "error": "Loading model..."}
        return {"reachable": True, "status": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}


def get_live_qwen_ctx(base_url: str = DEFAULT_QWEN_BASE_URL) -> int | None:
    """Query llama-server /slots for the real live n_ctx (never assumes 32k blindly)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    req = urllib.request.Request(f"{root}/slots", headers={"Authorization": f"Bearer {resolve_qwen_api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            slot = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
            val = int(slot.get("n_ctx") or 0)
            return val if val >= 4096 else None
    except Exception:
        return None


def doctor_status() -> dict[str, Any]:
    clis: dict[str, Any] = {}
    for agent in ("qwen", "codex", "gemini", "claude"):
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
    """Executes qwen, codex, or gemini with real-time streaming progress, cancellation, and full SSD diagnostic logs."""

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
        on_progress: ProgressCallback | None = None,
        log_dir: Path | None = None,
        dispatch_id: str = "",
        cancel_event: threading.Event | None = None,
        extra_folders: list[str] | None = None,
    ) -> RunResult:
        norm = normalize_agent(agent)
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}")
        validate_cost_policy(norm, effort, allow_high_cost)

        # Fast-path: Native ~400-token HTTP Qwen runner (20x lower overhead & 10x faster than Node.js qwen-code CLI!)
        if norm == "qwen" and os.environ.get("CRITTER_QWEN_BACKEND", "native").lower() != "cli":
            t_start = time.monotonic()
            base_url = os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL
            api_key = resolve_qwen_api_key()
            eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
            with qwen_slot_lock(timeout_s=float(timeout_s)):
                ready, ready_msg = ensure_qwen_server_ready(base_url)
                if not ready:
                    return RunResult(
                        ok=False, agent="qwen", model=eff_model, effort="local",
                        exit_code=1, duration_s=round(time.monotonic() - t_start, 2),
                        output="", stderr_tail=ready_msg,
                    )
                res = execute_native_qwen(
                    prompt=prompt, cwd=cwd, mode=mode, model=eff_model,
                    base_url=base_url, api_key=api_key, timeout_s=timeout_s,
                    on_progress=on_progress, log_dir=log_dir, dispatch_id=dispatch_id,
                    cancel_event=cancel_event, extra_folders=extra_folders,
                )
                return RunResult(
                    ok=res["ok"], agent="qwen", model=res["model"], effort="local",
                    exit_code=res["exit_code"], duration_s=res["duration_s"],
                    output=res["output"], stderr_tail=res["stderr_tail"],
                    timed_out=res["timed_out"], log_path=res["log_path"],
                    input_tokens=res["input_tokens"], output_tokens=res["output_tokens"],
                    stream_events=res["stream_events"],
                )

        t0 = time.monotonic()
        started_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        tmp = tempfile.TemporaryDirectory(prefix="critter-hq-run-", ignore_cleanup_errors=True)
        codex_out: Path | None = Path(tmp.name) / "last_msg.txt" if norm == "codex" else None

        try:
            argv, stdin_text, env_overrides, eff_model, secrets_to_hide = build_headless_invocation(
                agent=norm,
                prompt=prompt,
                cwd=cwd,
                mode=mode,
                model=model,
                effort=effort,
                codex_output_file=codex_out,
                extra_folders=extra_folders,
            )
            env = os.environ.copy()
            env.update(env_overrides)

            lock_ctx = qwen_slot_lock(timeout_s=float(timeout_s)) if norm == "qwen" else contextlib.nullcontext()
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []
            stream_events: list[dict[str, Any]] = []
            final_text_candidates: list[str] = []
            in_tokens = 0
            out_tokens = 0
            timed_out = False
            cancelled = False
            exit_code = -1
            pid = 0

            with lock_ctx:
                if norm == "qwen":
                    ready, ready_msg = ensure_qwen_server_ready(env_overrides.get("OPENAI_BASE_URL", DEFAULT_QWEN_BASE_URL))
                    if not ready:
                        return RunResult(
                            ok=False,
                            agent=norm,
                            model=eff_model,
                            effort="local",
                            exit_code=1,
                            duration_s=round(time.monotonic() - t0, 2),
                            output="",
                            stderr_tail=ready_msg,
                        )
                    if ready_msg == "auto-started" and on_progress:
                        on_progress({"kind": "started", "pid": 0, "elapsed_s": round(time.monotonic() - t0, 1), "summary": "Auto-started local Qwen server on 127.0.0.1:8081!"})

                proc = subprocess.Popen(
                    argv,
                    cwd=str(cwd),
                    env=env,
                    stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                pid = proc.pid
                if on_progress:
                    on_progress({"kind": "started", "pid": pid, "elapsed_s": 0.0, "summary": f"Process started (PID {pid})"})

                # Prepare live incremental diagnostic log path so crashes/hangs always leave a trail!
                live_log_path: Path | None = None
                if log_dir is not None:
                    try:
                        log_dir.mkdir(parents=True, exist_ok=True)
                        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                        safe_id = dispatch_id or f"pid{pid}"
                        live_log_path = log_dir / f"{stamp}-{norm}-{safe_id}.json"
                    except OSError:
                        live_log_path = None

                last_log_flush = [0.0]

                def _flush_log(*, finished: bool = False, exit_cd: int | None = None, out_s: str = "", err_s: str = "") -> None:
                    if live_log_path is None:
                        return
                    now_m = time.monotonic()
                    if not finished and (now_m - last_log_flush[0]) < 2.0:
                        return
                    last_log_flush[0] = now_m
                    try:
                        diag = {
                            "dispatch_id": dispatch_id,
                            "agent": norm,
                            "model": eff_model,
                            "effort": "local" if norm == "qwen" else effort,
                            "mode": mode,
                            "cwd": str(cwd),
                            "pid": pid,
                            "status": "finished" if finished else "running",
                            "started_at": started_iso,
                            "finished_at": dt.datetime.now(dt.timezone.utc).isoformat() if finished else None,
                            "duration_s": round(time.monotonic() - t0, 2),
                            "exit_code": exit_cd,
                            "timed_out": timed_out,
                            "cancelled": cancelled,
                            "input_tokens": in_tokens,
                            "output_tokens": out_tokens,
                            "argv_redacted": [redact_secrets(a, secrets_to_hide) for a in argv],
                            "prompt": redact_secrets(prompt, secrets_to_hide),
                            "stream_events": stream_events[-60:],
                            "output": out_s,
                            "stderr": err_s[-6000:],
                        }
                        tmp_lp = live_log_path.with_suffix(".tmp")
                        tmp_lp.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
                        tmp_lp.replace(live_log_path)
                    except OSError:
                        pass

                _flush_log(finished=False)

                # Feed prompt cleanly via stdin in a short helper thread so PIPE never deadlocks
                if stdin_text is not None and proc.stdin is not None:
                    def _write_stdin() -> None:
                        try:
                            assert proc.stdin is not None
                            proc.stdin.write(stdin_text)
                            proc.stdin.close()
                        except OSError:
                            pass
                    threading.Thread(target=_write_stdin, daemon=True).start()

                last_activity = [t0]

                def _drain_stderr() -> None:
                    assert proc.stderr is not None
                    for line in proc.stderr:
                        last_activity[0] = time.monotonic()
                        stderr_lines.append(line.rstrip("\r\n"))

                loop_broken = False
                saw_json_stream = False
                denied_actions: list[str] = []
                last_tool_sig: list[str] = ["", "0"]  # [sig, consecutive_count]

                def _drain_stdout() -> None:
                    nonlocal in_tokens, out_tokens, loop_broken, saw_json_stream
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        if timed_out or cancelled or loop_broken:
                            break
                        last_activity[0] = time.monotonic()
                        line = raw_line.rstrip("\r\n")
                        stdout_lines.append(line)
                        stripped = line.strip()
                        if not stripped.startswith("{"):
                            continue
                        try:
                            obj = json.loads(stripped)
                        except json.JSONDecodeError:
                            continue
                        saw_json_stream = True
                        if obj.get("event") == "result" and isinstance(obj.get("result"), dict):
                            for da in obj["result"].get("denied_actions") or []:
                                if isinstance(da, dict):
                                    denied_actions.append(str(da.get("display_name") or da.get("action") or "tool"))
                        ev, txt, it, ot = _extract_stream_progress(obj)
                        in_tokens = max(in_tokens, it)
                        out_tokens = max(out_tokens, ot)
                        if txt:
                            final_text_candidates.append(txt)
                        if ev:
                            ev["elapsed_s"] = round(time.monotonic() - t0, 1)
                            ev["pid"] = pid
                            stream_events.append(ev)
                            if on_progress and not (timed_out or cancelled or loop_broken):
                                on_progress(ev)
                            if ev.get("kind") in ("init", "tool", "result"):
                                _flush_log(finished=False)
                            if ev.get("kind") == "tool":
                                sig = f"{ev.get('tool') or ''}|{ev.get('target') or ''}"
                                if sig == last_tool_sig[0]:
                                    cnt = int(last_tool_sig[1]) + 1
                                    last_tool_sig[1] = str(cnt)
                                    if cnt >= 6:
                                        loop_broken = True
                                        stderr_lines.append(
                                            f"Aborted repetitive tool loop: {ev.get('tool')} called {cnt} times with identical arguments."
                                        )
                                        _kill_process_tree(pid)
                                        break
                                else:
                                    last_tool_sig[0] = sig
                                    last_tool_sig[1] = "1"

                t_err = threading.Thread(target=_drain_stderr, daemon=True)
                t_out = threading.Thread(target=_drain_stdout, daemon=True)
                t_err.start()
                t_out.start()

                last_hb = t0
                last_watchdog = t0
                stuck_strikes = 0
                watchdog_abort_reason = ""
                # Activity-aware timeout + lightweight local-Qwen progress watchdog:
                # Never kill a teammate making real progress on a long project; abort early only if Qwen confirms it's stuck (2x) or truly hung!
                idle_limit = float(timeout_s)
                hard_ceiling = float(max(timeout_s * 3, 1800)) if timeout_s >= 60 else float(timeout_s)
                while proc.poll() is None:
                    now = time.monotonic()
                    if cancel_event and cancel_event.is_set():
                        cancelled = True
                        _kill_process_tree(pid)
                        break
                    # Lightweight local-Qwen progress check every 60s once a paid agent has worked >= 90s
                    if norm != "qwen" and timeout_s >= 60 and (now - t0) >= 90.0 and (now - last_watchdog) >= 60.0:
                        last_watchdog = now
                        verdict = assess_progress_with_qwen(
                            objective=prompt[:260],
                            agent_name=f"{norm} ({eff_model})",
                            elapsed_s=now - t0,
                            recent_events=list(stream_events[-12:]),
                            api_key=resolve_qwen_api_key(),
                        )
                        if verdict:
                            if verdict["status"] == "progressing":
                                stuck_strikes = 0
                                last_activity[0] = now  # Confirmed real progress — keep working!
                                if on_progress:
                                    on_progress({
                                        "kind": "watchdog",
                                        "status": "progressing",
                                        "pid": pid,
                                        "elapsed_s": round(now - t0, 1),
                                        "summary": f"Progress OK ({verdict['reason'] or 'active work'})",
                                    })
                            elif verdict["status"] == "stuck":
                                stuck_strikes += 1
                                if on_progress:
                                    on_progress({
                                        "kind": "watchdog",
                                        "status": "stuck",
                                        "pid": pid,
                                        "elapsed_s": round(now - t0, 1),
                                        "summary": f"Stuck check {stuck_strikes}/2: {verdict['reason']}",
                                    })
                                if stuck_strikes >= 2:
                                    timed_out = True
                                    watchdog_abort_reason = verdict["reason"] or "Confirmed stuck by local Qwen watchdog"
                                    _kill_process_tree(pid)
                                    break
                    idle_s = now - last_activity[0]
                    if idle_s >= idle_limit or (now - t0) >= hard_ceiling:
                        timed_out = True
                        _kill_process_tree(pid)
                        break
                    if (now - last_hb) >= 12.0:
                        last_hb = now
                        _flush_log(finished=False)
                        if on_progress:
                            on_progress({
                                "kind": "heartbeat",
                                "pid": pid,
                                "elapsed_s": round(now - t0, 1),
                                "summary": f"Still working ({int(now - t0)}s elapsed, PID {pid})...",
                            })
                    time.sleep(0.2)

                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    _kill_process_tree(pid)
                t_out.join(timeout=2)
                t_err.join(timeout=2)
                exit_code = 124 if timed_out else (130 if cancelled else int(proc.returncode or 0))

            # Resolve best output text — NEVER leak raw NDJSON stream events as fake text output!
            raw_output = ""
            if norm == "codex" and codex_out and codex_out.is_file():
                raw_output = codex_out.read_text(encoding="utf-8", errors="replace").strip()
            if not raw_output and final_text_candidates:
                raw_output = final_text_candidates[-1]
            if not raw_output and not saw_json_stream:
                raw_output = "\n".join(stdout_lines).strip()

            output_clean = redact_secrets(raw_output, secrets_to_hide)
            stderr_clean = redact_secrets(clean_stderr_lines(stderr_lines), secrets_to_hide)
            if timed_out:
                t_msg = (
                    f"Aborted by Qwen progress watchdog: {watchdog_abort_reason}"
                    if watchdog_abort_reason
                    else f"Timed out after {timeout_s}s."
                )
                stderr_clean = (stderr_clean + f"\n{t_msg}").strip()
            if cancelled:
                stderr_clean = (stderr_clean + "\nStopped by Boss.").strip()
            if loop_broken and "Aborted repetitive tool loop" not in stderr_clean:
                stderr_clean = (stderr_clean + "\nAborted repetitive tool loop.").strip()
            if saw_json_stream and not output_clean:
                da_note = f" (denied tools: {', '.join(sorted(set(denied_actions)))})" if denied_actions else ""
                stderr_clean = (stderr_clean + f"\nAgent exited without producing a text response{da_note}.").strip()
            # Prefer explicit API error in output if stderr only had retry noise
            if exit_code != 0 and "[API Error:" in output_clean:
                stderr_clean = f"{output_clean}\n{stderr_clean}".strip()
            stderr_tail = "\n".join(stderr_clean.splitlines()[-12:])
            duration_s = round(time.monotonic() - t0, 2)

            # Finalize diagnostic log on SSD!
            log_path_str = ""
            if live_log_path is not None:
                _flush_log(finished=True, exit_cd=exit_code, out_s=output_clean, err_s=stderr_clean)
                if live_log_path.is_file():
                    log_path_str = str(live_log_path)

            return RunResult(
                ok=(exit_code == 0 and not timed_out and not cancelled and bool(output_clean)),
                agent=norm,
                model=eff_model,
                effort="local" if norm == "qwen" else effort,
                exit_code=exit_code,
                duration_s=duration_s,
                output=output_clean,
                stderr_tail=stderr_tail,
                timed_out=timed_out,
                log_path=log_path_str,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                stream_events=stream_events,
            )
        finally:
            try:
                tmp.cleanup()
            except OSError:
                pass


def run_deterministic_test_stage(workspace: Path, *, timeout_s: int = 45) -> dict[str, Any]:
    """Tier-0 zero-LLM-token fast deterministic test runner (CI script, targeted changed tests, or syntax check)."""
    t0 = time.monotonic()
    py = shutil.which("python") or sys.executable
    if os.name == "nt":
        win_py = Path(os.environ.get("USERPROFILE", "")) / "AppData" / "Local" / "Programs" / "Python" / "Python313" / "python.exe"
        if win_py.is_file():
            py = str(win_py)

    cmd: list[str]
    label: str
    root_tests = list(workspace.glob("test_*.py"))
    dir_tests = list((workspace / "tests").glob("test_*.py")) if (workspace / "tests").is_dir() else []
    all_tests = root_tests + dir_tests

    if (workspace / "scripts" / "ci.py").is_file():
        cmd = [py, "-B", "scripts/ci.py"]
        label = "python -B scripts/ci.py"
    elif (workspace / "jarvis_ci.py").is_file():
        cmd = [py, "-B", "jarvis_ci.py", "static"]
        label = "python -B jarvis_ci.py static"
    elif all_tests and len(all_tests) <= 15:
        cmd = [py, "-B", "-m", "unittest", "discover", "-v"]
        label = "python -B -m unittest discover -v"
    elif all_tests:
        # Large repo (>15 test files): run ONLY targeted tests matching changed files + py_compile so we NEVER hang 120s!
        diff_info = get_git_diff_summary(workspace, max_chars=200)
        changed = [f for f in diff_info.get("changed_files", []) if f]
        stems = {Path(f).stem.lower() for f in changed}
        matched = [
            str(p.relative_to(workspace))
            for p in all_tests
            if any(st in p.stem.lower() or p.stem.lower().replace("test_", "") in st for st in stems if len(st) >= 3)
        ][:6]
        changed_py = [f for f in changed if f.endswith(".py") and (workspace / f).is_file()]
        if matched:
            cmd = [py, "-B", "-m", "unittest", "-v", *matched]
            label = f"python -B -m unittest -v {' '.join(matched)}"
        elif changed_py:
            cmd = [py, "-B", "-m", "py_compile", *changed_py]
            label = f"python -B -m py_compile ({len(changed_py)} changed file(s))"
        else:
            return {"ok": True, "command": "(no changed Python tests)", "output": "No changed Python files to test.", "duration_s": 0.0}
    elif (workspace / "package.json").is_file() and shutil.which("npm"):
        cmd = [shutil.which("npm") or "npm", "test"]
        label = "npm test"
    else:
        py_files = [str(p.relative_to(workspace)) for p in list(workspace.rglob("*.py"))[:30]]
        if py_files:
            cmd = [py, "-B", "-m", "py_compile", *py_files]
            label = f"python -m py_compile ({len(py_files)} files)"
        else:
            return {"ok": True, "command": "(no automated test suite detected)", "output": "No test files found; skipped.", "duration_s": 0.0}

    try:
        kwargs: dict[str, Any] = {
            "cwd": str(workspace),
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": timeout_s,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(cmd, **kwargs)
        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        tail = "\n".join(combined.splitlines()[-35:])
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "command": label,
            "output": tail[-4000:],
            "duration_s": round(time.monotonic() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": 124, "command": label, "output": f"Test suite timed out after {timeout_s}s.", "duration_s": round(time.monotonic() - t0, 2)}
    except Exception as exc:
        return {"ok": False, "exit_code": 1, "command": label, "output": str(exc), "duration_s": round(time.monotonic() - t0, 2)}


def get_git_diff_summary(workspace: Path, *, max_chars: int = 5500) -> dict[str, Any]:
    """Return changed file list and compact git diff (0 LLM tokens!) for diff-only Review stage."""
    git_exe = shutil.which("git")
    if not git_exe or not (workspace / ".git").exists():
        # Non-git workspace: list recently modified files within last 5 minutes
        recent: list[str] = []
        now = time.time()
        for p in workspace.rglob("*"):
            if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.parts):
                try:
                    if now - p.stat().st_mtime <= 300:
                        recent.append(str(p.relative_to(workspace)).replace("\\", "/"))
                except OSError:
                    continue
        snippets: list[str] = []
        for rel in recent[:4]:
            try:
                txt = (workspace / rel).read_text(encoding="utf-8", errors="ignore")[:1200]
                snippets.append(f"=== {rel} ===\n{txt}")
            except OSError:
                continue
        return {"is_git": False, "changed_files": recent[:15], "diff": "\n\n".join(snippets)[:max_chars]}

    kwargs: dict[str, Any] = {"cwd": str(workspace), "capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace", "timeout": 10}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        st = subprocess.run([git_exe, "status", "--short"], **kwargs)
        changed = [ln[3:].strip() for ln in (st.stdout or "").splitlines() if len(ln) > 3]
        df = subprocess.run([git_exe, "diff", "--unified=3"], **kwargs)
        diff_txt = (df.stdout or "").strip()
        if len(diff_txt) > max_chars:
            diff_txt = diff_txt[:max_chars] + "\n... [diff truncated for token budget]"
        return {"is_git": True, "changed_files": changed[:25], "diff": diff_txt}
    except Exception as exc:
        return {"is_git": True, "changed_files": [], "diff": f"(git diff error: {exc})"}
