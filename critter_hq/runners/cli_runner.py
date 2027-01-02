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
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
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
    compute_dynamic_run_quota_cap,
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
    cached_input_tokens: int = 0


ProgressCallback = Callable[[dict[str, Any]], None]


def _context_only_tool_event(obj: dict[str, Any]) -> bool:
    item = obj.get("item")
    return (obj.get("type") in ("item.started", "item.completed") and isinstance(item, dict)
            and item.get("type") in ("command_execution", "tool_call", "mcp_tool_call", "collab_tool_call"))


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
    context_only: bool = False,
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
            "--no-subagents",
            "--no-read-memories",
            "-s", sandbox,
            "-c", 'approval_policy="never"',
            "--skip-git-repo-check",
            "--json",
        ]
        for img_path in extract_attached_image_paths(prompt):
            argv.extend(["-i", str(img_path)])
        if context_only:
            argv.extend(["--disable", "shell_tool", "--disable", "unified_exec", "--disable", "code_mode_host"])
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
            # Windows CreateProcess caps argv at 32,767 chars; keep head + TASK tail safely under the limit.
            if os.name == "nt" and len(guarded_prompt) > 26000:
                guarded_prompt = (
                    guarded_prompt[:14000]
                    + "\n\n... [middle context truncated to fit Windows command-line limit] ...\n\n"
                    + guarded_prompt[-11800:]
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
                "Use run_command to inspect relevant logs and run focused tests for your changes. "
                "NEVER call ask_question or ask_permission — work autonomously and note any assumptions in ## Remaining. "
                "Report the exact checks and any failures; a separate test stage will also verify them.]\n\n"
                + img_hint + prompt
                if mode == "edit"
                else (img_hint + prompt)
            )
            if os.name == "nt" and len(guarded_prompt) > 26000:
                guarded_prompt = (
                    guarded_prompt[:14000]
                    + "\n\n... [middle context truncated to fit Windows command-line limit] ...\n\n"
                    + guarded_prompt[-11800:]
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
        if stype in ("tool", "tool_call") and su.get("state") == "ACTIVE":
            tname = str(su.get("tool_name") or su.get("name") or "tool")
            params = (su.get("tool_info") or {}).get("parameters") if isinstance(su.get("tool_info"), dict) else {}
            target = ""
            if isinstance(params, dict):
                for key in ("AbsolutePath", "TargetFile", "Path", "DirectoryPath", "SearchPath", "CommandLine", "Query", "Url"):
                    val = params.get(key)
                    if isinstance(val, str) and val.strip():
                        target = val.strip()[:160]
                        break
            summary = f"Using {tname}: {target[:72]}" if target else f"Using {tname}"
            return {"kind": "tool", "tool": tname, "target": target, "summary": summary}, None, in_tok, out_tok
        if stype == "agent_response" and su.get("state") == "DONE" and (in_tok or out_tok):
            return {"kind": "thinking", "summary": f"Step done ({in_tok:,} in / {out_tok:,} out tok)"}, None, in_tok, out_tok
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
            cmd_txt = str(it_obj.get("command") or "")[:512]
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

    # A 503 means the existing shared server is still loading. Do not start a competing model.
    if status.get("loading"):
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            time.sleep(1.0)
            current = check_qwen_server(base_url)
            if current.get("reachable"):
                return True, "online after loading"
            if not current.get("loading"):
                return False, f"Local Qwen server stopped loading: {current.get('error', 'unavailable')}"
        return False, f"Local Qwen server is still loading after {int(wait_s)}s."

    # Do not spawn another server if the configured local port is already occupied.
    parsed = urllib.parse.urlparse(base_url)
    if parsed.hostname in ("127.0.0.1", "localhost") and parsed.port:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", parsed.port))
        except OSError as exc:
            if getattr(exc, "winerror", None) == 10048 or exc.errno in (48, 98):
                return False, (f"Local Qwen port {parsed.port} is occupied, but the server did not respond. "
                               "Check the existing process before restarting it.")
            return False, f"Could not check local Qwen port {parsed.port}: {exc}"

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
        return {"reachable": False, "status": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}


def try_optional_local_triage(objective: str, evidence: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
    """Brief read-only local triage. Never start a server or wait for a busy slot."""
    started = time.monotonic()
    base = (os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    key = resolve_qwen_api_key()
    try:
        with qwen_slot_lock(timeout_s=0.01):
            request = urllib.request.Request(root + "/slots", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(request, timeout=0.8) as response:
                slots = json.loads(response.read().decode("utf-8", errors="replace"))
            if not isinstance(slots, list) or not slots or not all(isinstance(slot, dict) and slot.get("is_processing") is False for slot in slots):
                return {"ok": False, "error": "Local model is busy or slot status is unavailable.", "duration_s": round(time.monotonic()-started, 2)}
            payload = {"model": os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL,
                       "messages": [{"role":"system", "content":"Briefly identify relevant files, likely checks and uncertainties from the supplied evidence. Do not invent facts. At most two short bullets."},
                                    {"role":"user", "content":f"Request: {objective[:1000]}\nWorkspace evidence:\n{evidence[:2200]}"}],
                       "temperature":0, "max_tokens":72, "cache_prompt":True,
                       "chat_template_kwargs":{"enable_thinking":False}}
            request = urllib.request.Request(base + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type":"application/json", "Authorization":f"Bearer {key}"}, method="POST")
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                data = json.loads(response.read().decode("utf-8", errors="replace"))
            message = ((data.get("choices") or [{}])[0].get("message") or {})
            output = re.sub(r"<think>.*?</think>", "", str(message.get("content") or ""), flags=re.S).strip()
            if not output:
                return {"ok":False, "error":"Local model returned no triage.", "duration_s":round(time.monotonic()-started, 2)}
            if (data.get("choices") or [{}])[0].get("finish_reason") == "length":
                output += "\n[Local triage was truncated.]"
            return {"ok":True, "output":"Local triage, verify against source:\n" + redact_secrets(output, [key]),
                    "duration_s":round(time.monotonic()-started, 2)}
    except (OSError, ValueError, TypeError, AttributeError, TimeoutError, urllib.error.URLError) as exc:
        return {"ok":False, "error":f"Local triage skipped: {type(exc).__name__}.", "duration_s":round(time.monotonic()-started, 2)}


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

    def __init__(
        self,
        codex_quota_provider: Callable[[], dict[str, Any]] | None = None,
        quota_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._codex_quota_provider = codex_quota_provider
        self._quota_provider = quota_provider
        self._codex_locks_guard = threading.Lock()
        self._codex_locks: dict[str, threading.Lock] = {}
        self._codex_run_baselines: dict[tuple[str, str], float] = {}
        self._provider_run_baselines: dict[tuple[str, str, str], float] = {}

    def _provider_quota_entry(self, provider: str) -> dict[str, Any]:
        norm = normalize_agent(provider)
        if self._quota_provider is not None:
            try:
                snap = self._quota_provider() or {}
                if isinstance(snap.get(norm), dict):
                    return snap[norm]
            except Exception:
                pass
        if norm == "codex" and self._codex_quota_provider is not None:
            try:
                return self._codex_quota_provider() or {}
            except Exception:
                return {}
        return {}

    def _provider_budget(self, provider: str, baseline: float | None = None) -> tuple[str, float | None]:
        """Dynamic 5h quota guard for codex, gemini, and claude scaled by time until the 5-hour reset."""
        norm = normalize_agent(provider)
        if norm not in ("codex", "gemini", "claude"):
            return "", None
        try:
            quota = self._provider_quota_entry(norm)
            window = quota.get("five_hour") or {}
            used = float(window["used_percent"])
            resets_at = str(window.get("resets_at") or "")
            observed = dt.datetime.fromisoformat(str(quota["as_of"]).replace("Z", "+00:00")).timestamp()
            now = time.time()
            if not quota.get("available") or not 0 <= used <= 100 or now - observed > 900 or observed > now + 60:
                return "", None  # Stale/missing snapshot: proceed and rely on reactive runtime 429 reroute
        except Exception:
            return "", None
        label = norm.capitalize()
        remaining = max(0.0, 100.0 - used)
        if used >= 95.0 or remaining <= 5.0:
            return f"{label} paused: five-hour quota is nearly exhausted ({used:.1f}% used).", used
        if baseline is not None:
            cap = compute_dynamic_run_quota_cap(max(0.0, 100.0 - baseline), resets_at, now_epoch=now)
            burned = used - baseline
            if cap > 0 and burned >= cap:
                return (
                    f"{label} stopped: single run consumed {burned:.1f}% of five-hour quota "
                    f"(dynamic cap {cap:.1f}% based on time until reset)."
                ), used
        return "", used

    def _codex_budget(self, baseline: float | None = None) -> tuple[str, float | None]:
        return self._provider_budget("codex", baseline)

    def codex_preflight(self) -> str | None:
        """Return a quota pause reason if Codex is genuinely exhausted, else None."""
        if self._codex_quota_provider is None and self._quota_provider is None:
            return None
        return self._provider_budget("codex")[0] or None

    def execute(self, *, agent: str, **kwargs: Any) -> RunResult:
        budget_id = kwargs.pop("budget_id", "")
        office_id = str(kwargs.pop("office_id", "") or "__default__")
        norm = normalize_agent(agent)
        if norm not in ("codex", "gemini", "claude"):
            return self._execute_unchecked(agent=agent, **kwargs)
        model = kwargs.get("model") or (DEFAULT_CODEX_MODEL if norm == "codex" else "")
        effort = kwargs.get("effort", "low")
        if norm != "codex":
            reason, baseline = self._provider_budget(norm)
            if reason:
                return RunResult(False, norm, model, effort, 1, 0, "", reason)
            if budget_id and baseline is not None:
                baseline = self._provider_run_baselines.setdefault((office_id, budget_id, norm), baseline)
                reason, _ = self._provider_budget(norm, baseline)
                if reason:
                    return RunResult(False, norm, model, effort, 1, 0, "", reason)
            return self._execute_unchecked(
                agent=agent,
                quota_check=(lambda: self._provider_budget(norm, baseline)[0]) if baseline is not None else None,
                **kwargs,
            )
        with self._codex_locks_guard:
            office_lock = self._codex_locks.setdefault(office_id, threading.Lock())
        if not office_lock.acquire(blocking=False):
            return RunResult(False, "codex", model, effort, 1, 0, "", "Codex paused: another Codex dispatch is already running in this office.")
        try:
            reason, baseline = self._provider_budget("codex")
            if reason:
                return RunResult(False, "codex", model, effort, 1, 0, "", reason)
            if budget_id and baseline is not None:
                baseline = self._codex_run_baselines.setdefault((office_id, budget_id), baseline)
                reason, _ = self._provider_budget("codex", baseline)
                if reason:
                    return RunResult(False, "codex", model, effort, 1, 0, "", reason)
            return self._execute_unchecked(agent=agent, quota_check=lambda: self._provider_budget("codex", baseline)[0], **kwargs)
        finally:
            office_lock.release()

    def _execute_unchecked(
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
        quota_check: Callable[[], str] | None = None,
        context_only: bool = False,
    ) -> RunResult:
        norm = normalize_agent(agent)
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}")
        validate_cost_policy(norm, effort, allow_high_cost)
        if cancel_event and cancel_event.is_set():
            return RunResult(ok=False, agent=norm, model=model or "", effort=effort, exit_code=130,
                             duration_s=0, output="", stderr_tail="Stopped by Boss.")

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
                    context_only=context_only,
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
                context_only=context_only,
            )
            env = os.environ.copy()
            env.update(env_overrides)

            lock_ctx = qwen_slot_lock(timeout_s=float(timeout_s)) if norm == "qwen" else contextlib.nullcontext()
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []
            stream_events: list[dict[str, Any]] = []
            final_text_candidates: list[str] = []
            in_tokens = 0
            cached_in_tokens = 0
            out_tokens = 0
            timed_out = False
            cancelled = False
            context_violation = False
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

                def _safe_progress(ev: dict[str, Any]) -> None:
                    if not on_progress:
                        return
                    try:
                        on_progress(ev)
                    except Exception:
                        pass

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
                _safe_progress({"kind": "started", "pid": pid, "elapsed_s": 0.0, "summary": f"Process started (PID {pid})"})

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
                            "cached_input_tokens": cached_in_tokens,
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

                saw_json_stream = False
                denied_actions: list[str] = []

                def _drain_stdout() -> None:
                    nonlocal in_tokens, out_tokens, cached_in_tokens, saw_json_stream, context_violation
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        if timed_out or cancelled:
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
                        if norm == "codex" and context_only and _context_only_tool_event(obj):
                            context_violation = True
                            _kill_process_tree(pid)
                            break
                        saw_json_stream = True
                        if obj.get("event") == "result" and isinstance(obj.get("result"), dict):
                            for da in obj["result"].get("denied_actions") or []:
                                if isinstance(da, dict):
                                    denied_actions.append(str(da.get("display_name") or da.get("action") or "tool"))
                        ev, txt, it, ot = _extract_stream_progress(obj)
                        usage = obj.get("usage")
                        if isinstance(usage, dict):
                            cached_in_tokens = max(cached_in_tokens, int(usage.get("cached_input_tokens") or 0))
                        in_tokens = max(in_tokens, it)
                        out_tokens = max(out_tokens, ot)
                        if txt:
                            final_text_candidates.append(txt)
                        if ev:
                            ev["elapsed_s"] = round(time.monotonic() - t0, 1)
                            ev["pid"] = pid
                            stream_events.append(ev)
                            if not (timed_out or cancelled):
                                _safe_progress(ev)
                            if ev.get("kind") in ("init", "tool", "result"):
                                _flush_log(finished=False)

                t_err = threading.Thread(target=_drain_stderr, daemon=True)
                t_out = threading.Thread(target=_drain_stdout, daemon=True)
                t_err.start()
                t_out.start()

                last_hb = t0
                last_quota_check = t0
                last_watchdog = t0
                stuck_strikes = 0
                quota_stop_reason = ""
                timeout_reason = ""
                # Real silence guard: if a CLI produces zero output/events for 240s, stop & escalate instead of hanging!
                idle_limit = min(float(timeout_s), 240.0)
                hard_ceiling = float(timeout_s)
                try:
                    while proc.poll() is None:
                        now = time.monotonic()
                        if quota_check and now - last_quota_check >= 2:
                            last_quota_check = now
                            quota_stop_reason = quota_check()
                            if quota_stop_reason:
                                _kill_process_tree(pid)
                                break
                        if cancel_event and cancel_event.is_set():
                            cancelled = True
                            _kill_process_tree(pid)
                            break
                        idle_s = now - last_activity[0]
                        if idle_s >= idle_limit:
                            timed_out = True
                            timeout_reason = f"Timed out after {int(idle_s)}s of silence (no output or tool activity)."
                            _kill_process_tree(pid)
                            break
                        if (now - t0) >= hard_ceiling:
                            timed_out = True
                            timeout_reason = f"Timed out after {timeout_s}s."
                            _kill_process_tree(pid)
                            break
                        # Active progress watchdog: past 180s, ask local Qwen every 60s whether real progress is being made
                        if norm != "qwen" and (now - t0) >= 180.0 and (now - last_watchdog) >= 60.0:
                            last_watchdog = now
                            verdict = assess_progress_with_qwen(
                                objective=prompt[:260],
                                agent_name=norm,
                                elapsed_s=now - t0,
                                recent_events=list(stream_events[-12:]),
                                api_key=resolve_qwen_api_key(),
                                timeout_s=4.0,
                            )
                            if verdict:
                                _safe_progress({
                                    "kind": "watchdog",
                                    "status": verdict["status"],
                                    "pid": pid,
                                    "elapsed_s": round(now - t0, 1),
                                    "summary": verdict["reason"] or verdict["status"],
                                })
                                if verdict["status"] == "stuck":
                                    stuck_strikes += 1
                                    if stuck_strikes >= 2 or (now - t0) >= 240.0:
                                        timed_out = True
                                        timeout_reason = f"Stopped by progress watchdog: {verdict['reason'] or 'agent stuck'}."
                                        _kill_process_tree(pid)
                                        break
                                else:
                                    stuck_strikes = 0
                        if (now - last_hb) >= 12.0:
                            last_hb = now
                            _flush_log(finished=False)
                            _safe_progress({
                                "kind": "heartbeat",
                                "pid": pid,
                                "elapsed_s": round(now - t0, 1),
                                "summary": f"Still working ({int(now - t0)}s elapsed, PID {pid})...",
                            })
                        time.sleep(0.2)
                finally:
                    if proc.poll() is None:
                        _kill_process_tree(pid)

                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    _kill_process_tree(pid)
                t_out.join(timeout=2)
                t_err.join(timeout=2)
                exit_code = 124 if timed_out else (130 if cancelled else (1 if quota_stop_reason or context_violation else int(proc.returncode or 0)))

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
                t_msg = timeout_reason or f"Timed out after {timeout_s}s."
                stderr_clean = (stderr_clean + f"\n{t_msg}").strip()
            if cancelled:
                stderr_clean = (stderr_clean + "\nStopped by Boss.").strip()
            if quota_stop_reason:
                stderr_clean = (stderr_clean + "\n" + quota_stop_reason).strip()
            if context_violation:
                stderr_clean = (stderr_clean + "\nContext-only advisor attempted a tool call; planning stopped before accepting its result.").strip()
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
                cached_input_tokens=cached_in_tokens,
            )
        finally:
            try:
                tmp.cleanup()
            except OSError:
                pass


def compact_test_failures(output: str, max_chars: int = 9000) -> str:
    """Keep each unittest failure and traceback before the summary, within a fixed budget."""
    text = (output or "").strip()
    starts = list(re.finditer(r"(?m)^(?:FAIL|ERROR): .+$", text))
    if not starts:
        return text[-max_chars:]
    per_failure = max(180, (max_chars - 500) // len(starts))
    chunks = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        section = text[match.start():end].strip()
        if len(section) > per_failure:
            section = section[:per_failure // 2] + "\n... [failure truncated] ...\n" + section[-per_failure // 2:]
        chunks.append(section)
    combined = "\n\n".join(chunks)
    if len(combined) > max_chars:
        return combined[:max_chars - 50] + "\n[Additional failures truncated.]"
    return combined


def run_deterministic_test_stage(workspace: Path, *, timeout_s: int = 45,
                                 changed_files: list[str] | None = None) -> dict[str, Any]:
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
        changed = changed_files if changed_files is not None else get_git_diff_summary(workspace, max_chars=200).get("changed_files", [])
        changed_tests = [f for f in changed if Path(f).name.startswith("test_")
                         and f.endswith(".py") and (workspace / f).is_file()]
        if changed_files is not None:
            for source in changed:
                if source.endswith('.py') and not Path(source).name.startswith('test_'):
                    candidate = 'test_' + Path(source).stem + '.py'
                    if (workspace / candidate).is_file() and candidate not in changed_tests:
                        changed_tests.append(candidate)
        if changed_tests:
            cmd = [py, "-B", "-m", "unittest", "-v", *changed_tests[:6]]
            label = "python -B -m unittest -v " + " ".join(changed_tests[:6])
            label += " (focused tests)"
        else:
            cmd = [py, "-B", "jarvis_ci.py", "static"]
            label = "python -B jarvis_ci.py static (behavior not verified)"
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
            "output": compact_test_failures(combined) if proc.returncode != 0 else tail[-4000:],
            "duration_s": round(time.monotonic() - t0, 2),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": 124, "command": label, "output": f"Test suite timed out after {timeout_s}s.", "duration_s": round(time.monotonic() - t0, 2)}
    except Exception as exc:
        return {"ok": False, "exit_code": 1, "command": label, "output": str(exc), "duration_s": round(time.monotonic() - t0, 2)}


def snapshot_changed_file_hashes(workspace: Path) -> dict[str, str] | None:
    """Capture dirty file contents so a run does not confuse old changes with its own."""
    git = shutil.which("git")
    if not git or not (workspace / ".git").exists():
        return None
    try:
        status = subprocess.run([git, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=workspace, capture_output=True, timeout=10, check=True).stdout
        entries = status.split(b"\0")
        hashes: dict[str, str] = {}
        index = 0
        while index < len(entries):
            entry = entries[index]
            index += 1
            if len(entry) < 4:
                continue
            name = os.fsdecode(entry[3:]).replace("\\", "/")
            if entry[:1] in (b"R", b"C") or entry[1:2] in (b"R", b"C"):
                index += 1
            path = workspace / name
            digest = hashlib.sha256(entry[:2])
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(65536), b""):
                        digest.update(chunk)
            hashes[name] = digest.hexdigest()
        return hashes
    except (OSError, subprocess.SubprocessError):
        return None


def snapshot_worktree(workspace: Path) -> str | None:
    """Fingerprint tracked and untracked changes, including already-dirty file contents."""
    git = shutil.which("git")
    if not git or not (workspace / ".git").exists():
        return None
    try:
        status = subprocess.run([git, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
                                cwd=workspace, capture_output=True, timeout=10, check=True).stdout
        digest = hashlib.sha256(status)
        head = subprocess.run([git, "rev-parse", "HEAD"], cwd=workspace,
                              capture_output=True, timeout=10, check=True).stdout
        digest.update(head)
        staged = subprocess.run([git, "diff", "--cached", "--raw", "--abbrev=40", "-z", "--no-ext-diff"], cwd=workspace,
                                capture_output=True, timeout=10, check=True).stdout
        digest.update(staged)
        entries = status.split(b"\0")
        index = 0
        while index < len(entries):
            entry = entries[index]
            index += 1
            if len(entry) < 4:
                continue
            name = os.fsdecode(entry[3:])
            if entry[:1] in (b"R", b"C") or entry[1:2] in (b"R", b"C"):
                index += 1
            path = workspace / name
            try:
                if path.is_file() and not path.is_symlink():
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(65536), b""):
                            digest.update(chunk)
            except OSError:
                return None
        return digest.hexdigest()
    except (OSError, subprocess.SubprocessError):
        return None


def get_repo_brief_context(workspace: Path) -> str:
    """Gather fast (<50ms), zero-token repo orientation for the Prompt Enhancer (branch, recent commits, handoff)."""
    parts: list[str] = []
    try:
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(workspace), capture_output=True, text=True, timeout=3,
        )
        if br.returncode == 0 and br.stdout.strip():
            parts.append(f"Current git branch: {br.stdout.strip()}")
        lg = subprocess.run(
            ["git", "log", "-n", "5", "--oneline"],
            cwd=str(workspace), capture_output=True, text=True, timeout=3,
        )
        if lg.returncode == 0 and lg.stdout.strip():
            parts.append("Recent commits:\n" + lg.stdout.strip()[:700])
        st = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(workspace), capture_output=True, text=True, timeout=3,
        )
        if st.returncode == 0 and st.stdout.strip():
            parts.append("Modified/untracked files:\n" + st.stdout.strip()[:500])
    except Exception:
        pass
    for rel in ("docs/PROJECT_HANDOFF.md", "PROJECT_HANDOFF.md", "PROJECT_GRAPH.md", "README.md"):
        fp = workspace / rel
        if fp.is_file():
            try:
                head = fp.read_text(encoding="utf-8", errors="ignore").strip()[:1600]
                if head:
                    parts.append(f"=== {rel} (top) ===\n{head}")
                    break
            except OSError:
                pass
    return "\n\n".join(parts)[:2800]


def get_git_diff_summary(
    workspace: Path,
    *,
    max_chars: int = 5500,
    only_files: list[str] | None = None,
) -> dict[str, Any]:
    """Return changed file list and compact git diff (0 LLM tokens!) for diff-only Review stage.

    When `only_files` is provided (files modified during the current run), scopes the diff strictly to those files
    so pre-existing dirty files or large built bundles never truncate the current run's diff!
    """
    git_exe = shutil.which("git")
    scoped = [f for f in (only_files or []) if f and not f.startswith("..")]
    if not git_exe or not (workspace / ".git").exists():
        # Non-git workspace: list recently modified files within last 5 minutes
        recent: list[str] = list(scoped)
        if not recent:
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
        all_changed = [ln[3:].strip() for ln in (st.stdout or "").splitlines() if len(ln) > 3]
        changed = scoped if scoped else all_changed
        diff_cmd = [git_exe, "diff", "--unified=3", "HEAD", "--", *scoped] if scoped else [git_exe, "diff", "--unified=3", "HEAD", "--"]
        df = subprocess.run(diff_cmd, **kwargs)
        diff_txt = (df.stdout or "").strip()
        # Include previews of newly created untracked files in `scoped` (git diff HEAD skips untracked files!)
        if scoped:
            untracked_chunks: list[str] = []
            for rel in scoped:
                if f"a/{rel}" not in diff_txt and f"b/{rel}" not in diff_txt:
                    fp = workspace / rel
                    if fp.is_file() and fp.stat().st_size <= 64_000:
                        try:
                            content = fp.read_text(encoding="utf-8", errors="ignore")[:2000]
                            untracked_chunks.append(f"=== NEW FILE: {rel} ===\n{content}")
                        except OSError:
                            pass
            if untracked_chunks:
                diff_txt = (diff_txt + "\n\n" + "\n\n".join(untracked_chunks)).strip()
        if len(diff_txt) > max_chars:
            diff_txt = diff_txt[:max_chars] + "\n... [diff truncated for token budget]"
        return {"is_git": True, "changed_files": changed[:25], "diff": diff_txt}
    except Exception as exc:
        return {"is_git": True, "changed_files": [], "diff": f"(git diff error: {exc})"}
