"""Ultra-light native HTTP tool-calling engine for local Qwen (Mochi).

Replaces the 8,135-token Node.js qwen-code CLI wrapper with a ~450-token direct
OpenAI-compatible tool loop against 127.0.0.1:8081/v1/chat/completions:
- 0.02s startup (vs ~14s Node.js cold start)
- JARVIS-proven stability: temperature=0, cache_prompt=True, enable_thinking=False on mechanical turns
- Bounded local tools: list_files, read_lines (max 100 lines), grep_files, apply_edit, write_file
- Transparent Web & GitHub tools: web_search, github_search, fetch_url (SSRF-safe, HTML-stripped, capped)
- Anti-breakdown guards: rolling old-tool-result pruning, malformed-JSON auto-retry, text-only edit nudge,
  CRLF/whitespace-tolerant apply_edit with closest-line recovery hints, and no-op edit detection
"""
from __future__ import annotations

import ast
import datetime as dt
import html
import hashlib
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from critter_hq.core.policy import DEFAULT_QWEN_BASE_URL, DEFAULT_QWEN_MODEL, redact_secrets

SKIP_DIRS = frozenset({".git", ".data", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"})
_USER_AGENT = "CritterHQ-Mochi/1.0 (+https://github.com/ABCPeter123/critter-hq)"

_READ_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the workspace or a subdirectory (up to 80 paths).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Optional relative subdirectory (default workspace root)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": "Read a bounded line range (max 100 lines) from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (max start_line+99)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_files",
            "description": "Search workspace files for a regex or literal pattern (returns up to 20 file:line matches).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal substring to search"},
                    "subdir": {"type": "string", "description": "Optional relative subdirectory (e.g. 'ui' or 'critter_hq')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live web for documentation, APIs, error fixes, or libraries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_search",
            "description": "Search public GitHub repositories for open-source tools, libraries, or reference implementations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "GitHub search query (e.g. 'python sqlite fts5 knowledge graph')"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a public https:// web page, docs URL, or raw GitHub file and return clean readable text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public https:// URL to fetch"},
                },
                "required": ["url"],
            },
        },
    },
]

_EDIT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "apply_edit",
            "description": "Replace exact target text with replacement text in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "target": {"type": "string", "description": "Exact existing text to replace"},
                    "replacement": {"type": "string", "description": "Complete drop-in replacement text (empty string to delete)"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a workspace file with full content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def _safe_resolve(cwd: Path, rel: str, extra_roots: list[Path] | None = None) -> Path | None:
    try:
        roots = [cwd.resolve()] + [r.resolve() for r in (extra_roots or []) if r.is_dir()]
        p_rel = Path(rel)
        candidate = p_rel.resolve() if p_rel.is_absolute() else (roots[0] / rel).resolve()
        for root in roots:
            if str(candidate) == str(root) or str(candidate).startswith(str(root) + os.sep):
                return candidate
        return None
    except OSError:
        return None


def _is_public_url(url: str) -> tuple[bool, str]:
    """Validate URL is public http(s) and does not point to localhost or private LAN ranges."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "Only public http:// or https:// URLs are allowed."
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return False, "Localhost URLs are blocked for safety."
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False, f"Private/internal IP {ip} is blocked."
    except OSError:
        pass
    return True, ""


def _strip_html(raw: str) -> str:
    txt = re.sub(r"(?is)<(script|style|noscript|svg).*?>.*?</\1>", " ", raw)
    txt = re.sub(r"(?is)<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _tool_list_files(cwd: Path, args: dict[str, Any], extra_roots: list[Path] | None = None) -> str:
    sub = str(args.get("subdir") or "").strip()
    base = _safe_resolve(cwd, sub, extra_roots) if sub else cwd.resolve()
    if not base or not base.exists():
        return f"ERROR: Directory not found: {sub}"
    root = cwd.resolve()
    found: list[str] = []
    for p in sorted(base.rglob("*")):
        if len(found) >= 80:
            break
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            try:
                found.append(str(p.relative_to(root)).replace("\\", "/"))
            except ValueError:
                found.append(str(p))
    return "\n".join(found) if found else "(empty directory)"


def _tool_read_lines(cwd: Path, args: dict[str, Any], extra_roots: list[Path] | None = None) -> str:
    rel = str(args.get("path") or "").strip()
    fp = _safe_resolve(cwd, rel, extra_roots)
    if not fp or not fp.is_file():
        return f"ERROR: File not found: {rel}"
    try:
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"ERROR: Could not read {rel}: {exc}"
    total = len(lines)
    start = max(1, int(args.get("start_line") or 1))
    end = min(total, int(args.get("end_line") or (start + 99)), start + 99)
    body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
    return f"=== {rel} (lines {start}-{end} of {total}) ===\n{body}"


def _tool_grep_files(cwd: Path, args: dict[str, Any], extra_roots: list[Path] | None = None) -> str:
    pat = str(args.get("pattern") or "").strip()
    if not pat:
        return "ERROR: pattern is required."
    sub = str(args.get("subdir") or "").strip()
    base = _safe_resolve(cwd, sub, extra_roots) if sub else cwd.resolve()
    if not base or not base.exists():
        return f"ERROR: Directory not found: {sub}"
    try:
        rx = re.compile(pat, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pat), re.IGNORECASE)

    matches: list[str] = []
    root = cwd.resolve()
    for p in sorted(base.rglob("*")):
        if len(matches) >= 20:
            break
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".db", ".sqlite", ".pyc", ".exe", ".dll"}:
            continue
        try:
            if p.stat().st_size > 256_000:
                continue
            rel = str(p.relative_to(root)).replace("\\", "/")
            for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                if rx.search(ln):
                    matches.append(f"{rel}:{idx}: {ln.strip()[:120]}")
                    if len(matches) >= 20:
                        break
        except OSError:
            continue
    return "\n".join(matches) if matches else f"(no matches for {pat!r})"


def _tool_web_search(args: dict[str, Any]) -> str:
    q = str(args.get("query") or "").strip()
    if not q:
        return "ERROR: query is required."
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(q)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10.0) as r:
            body = r.read(160_000).decode("utf-8", errors="replace")
        links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', body, re.I | re.S)
        snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', body, re.I | re.S)
        out: list[str] = []
        for idx, (href, title_html) in enumerate(links[:5]):
            clean_url = html.unescape(href)
            if "uddg=" in clean_url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(clean_url).query)
                if qs.get("uddg"):
                    clean_url = qs["uddg"][0]
            title = _strip_html(title_html)[:110]
            snip = _strip_html(snips[idx])[:180] if idx < len(snips) else ""
            out.append(f"{idx + 1}. {title}\n   URL: {clean_url}\n   {snip}")
        if out:
            return "\n".join(out)
        return _tool_github_search({"query": q})
    except Exception as exc:
        return f"ERROR: web_search failed ({exc})"


def _tool_github_search(args: dict[str, Any]) -> str:
    q = str(args.get("query") or "").strip()
    if not q:
        return "ERROR: query is required."
    url = "https://api.github.com/search/repositories?per_page=5&sort=stars&q=" + urllib.parse.quote_plus(q)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as r:
            data = json.loads(r.read(160_000).decode("utf-8", errors="replace"))
        items = data.get("items") or []
        if not items:
            return f"(no GitHub repositories found for {q!r})"
        out: list[str] = []
        for idx, it in enumerate(items[:5], start=1):
            name = it.get("full_name") or ""
            stars = it.get("stargazers_count") or 0
            lang = it.get("language") or ""
            desc = str(it.get("description") or "").strip()[:160]
            hurl = it.get("html_url") or ""
            out.append(f"{idx}. {name} ({stars}★, {lang})\n   URL: {hurl}\n   {desc}")
        return "\n".join(out)
    except Exception as exc:
        return f"ERROR: github_search failed ({exc})"


def _tool_fetch_url(args: dict[str, Any]) -> str:
    url = str(args.get("url") or "").strip()
    ok, err = _is_public_url(url)
    if not ok:
        return f"ERROR: {err}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10.0) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            raw = r.read(120_000).decode("utf-8", errors="replace")
        text = _strip_html(raw) if ("html" in ctype or "<html" in raw[:300].lower()) else raw.strip()
        if len(text) > 3200:
            text = text[:3200] + "\n... [truncated]"
        return f"=== FETCHED {url} ===\n{text}"
    except Exception as exc:
        return f"ERROR: fetch_url failed for {url} ({exc})"


def _tool_apply_edit(cwd: Path, args: dict[str, Any], edited_files: set[str]) -> str:
    rel = str(args.get("path") or "").strip()
    target = str(args.get("target") or "")
    replacement = str(args.get("replacement") or "")
    fp = _safe_resolve(cwd, rel)
    if not fp or not fp.is_file():
        return f"ERROR: File not found: {rel}"
    if not target:
        return "ERROR: target must be non-empty."
    if target == replacement:
        return f"ERROR: No-op edit rejected in {rel} (target and replacement are identical)."
    try:
        raw = fp.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"ERROR: Could not read {rel}: {exc}"

    had_crlf = "\r\n" in raw
    norm_raw = raw.replace("\r\n", "\n")
    norm_tgt = target.replace("\r\n", "\n")
    norm_rep = replacement.replace("\r\n", "\n")

    if norm_tgt in norm_raw:
        if norm_raw.count(norm_tgt) != 1:
            return f"ERROR: target appears multiple times in {rel}; include more surrounding context."
        new_text = norm_raw.replace(norm_tgt, norm_rep, 1)
    else:
        raw_lines = norm_raw.splitlines()
        tgt_lines = norm_tgt.splitlines()
        matched_at = -1
        # Pass 1: ignore trailing whitespace per line
        trailing_hits = [i for i in range(len(raw_lines) - len(tgt_lines) + 1)
                         if all(raw_lines[i + j].rstrip() == tgt_lines[j].rstrip() for j in range(len(tgt_lines)))]
        if len(trailing_hits) > 1:
            return f"ERROR: target appears multiple times in {rel}; include more surrounding context."
        if trailing_hits:
            matched_at = trailing_hits[0]
        # Pass 2: ignore leading & trailing whitespace if unique match, AND preserve original indentation!
        preserve_indent = ""
        if matched_at < 0 and len(tgt_lines) >= 1:
            stripped_tgt = [ln.strip() for ln in tgt_lines]
            hits = [
                i
                for i in range(len(raw_lines) - len(tgt_lines) + 1)
                if all(raw_lines[i + j].strip() == stripped_tgt[j] for j in range(len(tgt_lines)))
            ]
            if len(hits) == 1:
                matched_at = hits[0]
                orig_first = raw_lines[matched_at]
                orig_indent = orig_first[: len(orig_first) - len(orig_first.lstrip())]
                tgt_first = tgt_lines[0]
                tgt_indent = tgt_first[: len(tgt_first) - len(tgt_first.lstrip())]
                if orig_indent and not tgt_indent:
                    preserve_indent = orig_indent
        if matched_at >= 0:
            rep_lines = norm_rep.splitlines()
            if preserve_indent:
                rep_lines = [
                    (preserve_indent + ln if (ln.strip() and not ln.startswith(preserve_indent)) else ln)
                    for ln in rep_lines
                ]
            new_lines = raw_lines[:matched_at] + rep_lines + raw_lines[matched_at + len(tgt_lines) :]
            new_text = "\n".join(new_lines) + ("\n" if norm_raw.endswith("\n") else "")
        else:
            first_key = next((ln.strip() for ln in tgt_lines if len(ln.strip()) >= 6), "")
            search_keys = [k for k in (first_key, (first_key.split()[0] if first_key else "")) if len(k) >= 4]
            hint = ""
            for sk in search_keys:
                for idx, ln in enumerate(raw_lines, start=1):
                    if sk in ln:
                        lo = max(1, idx - 3)
                        hi = min(len(raw_lines), idx + max(12, len(tgt_lines) + 4))
                        snip = "\n".join(f"{k}: {raw_lines[k - 1]}" for k in range(lo, hi + 1))
                        hint = f"\nNearby actual lines in {rel}:\n{snip}"
                        break
                if hint:
                    break
            return f"ERROR: target text not found in {rel}. Copy exact text from file.{hint}"

    # Instant Python AST syntax guard: never write broken Python syntax/indentation to disk!
    if fp.suffix.lower() == ".py":
        try:
            ast.parse(new_text, filename=rel)
        except SyntaxError as exc:
            return f"ERROR: Edit rejected — would cause Python {exc.__class__.__name__} at line {exc.lineno}: {exc.msg}. Fix indentation/syntax and retry."

    out_text = new_text.replace("\n", "\r\n") if had_crlf else new_text
    try:
        fp.write_text(out_text, encoding="utf-8")
    except OSError as exc:
        return f"ERROR: Could not write {rel}: {exc}"

    rel_norm = str(fp.relative_to(cwd.resolve())).replace("\\", "/")
    edited_files.add(rel_norm)
    delta = len(norm_rep.splitlines()) - len(norm_tgt.splitlines())
    return f"OK: updated {rel_norm} (line delta {delta:+d})."


def _tool_write_file(cwd: Path, args: dict[str, Any], edited_files: set[str]) -> str:
    rel = str(args.get("path") or "").strip()
    content = str(args.get("content") or "")
    fp = _safe_resolve(cwd, rel)
    if not fp:
        return f"ERROR: Path outside workspace: {rel}"
    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"ERROR: Could not write {rel}: {exc}"
    rel_norm = str(fp.relative_to(cwd.resolve())).replace("\\", "/")
    edited_files.add(rel_norm)
    return f"OK: wrote {rel_norm} ({len(content)} chars)."


def _prune_old_tool_messages(messages: list[dict[str, Any]], keep_recent: int = 6) -> None:
    """Compact older verbose tool outputs in-place so multi-turn runs stay fast & never overflow VRAM."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent:
        return
    for idx in tool_indices[:-keep_recent]:
        txt = str(messages[idx].get("content") or "")
        if len(txt) > 350:
            first_line = txt.splitlines()[0][:180]
            messages[idx]["content"] = f"{first_line}\n... [compacted earlier tool output ({len(txt)} chars)]"


def _tool_run_tests(cwd: Path, args: dict[str, Any]) -> str:
    """Run selected workspace unittest files without a shell."""
    paths = args.get("files")
    if not isinstance(paths, list) or not 1 <= len(paths) <= 6:
        return "ERROR: Provide 1 to 6 Python test files."
    safe = []
    for item in paths:
        if not isinstance(item, str):
            return "ERROR: Test paths must be strings."
        path = _safe_resolve(cwd, item)
        if not path or not path.is_file() or not path.name.startswith("test_") or path.suffix != ".py":
            return "ERROR: Each test must be an existing test_*.py inside the workspace."
        safe.append(str(path.relative_to(cwd.resolve())))
    try:
        result = subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", *safe],
                                cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=60,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        output = (result.stdout + "\n" + result.stderr).strip()
        return f"exit={result.returncode}\n" + output[-9000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"ERROR: Test execution failed: {exc}"


def execute_native_qwen(
    *,
    prompt: str,
    cwd: Path,
    mode: str = "read-only",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: int = 180,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    log_dir: Path | None = None,
    dispatch_id: str = "",
    cancel_event: threading.Event | None = None,
    max_turns: int = 20,
    extra_folders: list[str] | None = None,
    context_only: bool = False,
) -> dict[str, Any]:
    """Run a fast, bounded, zero-bloat OpenAI tool-calling loop directly against local llama-server."""
    t0 = time.monotonic()
    started_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"
    secrets = [api_key]
    extra_roots = [Path(p) for p in (extra_folders or []) if p and Path(p).is_dir()]

    tools = list(_READ_TOOLS) + (list(_EDIT_TOOLS) if mode in ("edit", "full") else [])
    if mode in ("edit", "full"):
        tools.append({"type": "function", "function": {"name": "run_tests",
            "description": "Run up to six Python unittest test_*.py files in the workspace, with a 60-second limit.",
            "parameters": {"type": "object", "properties": {"files": {"type": "array", "items": {"type": "string"}}}, "required": ["files"]}}})
    if context_only and mode == "read-only":
        sys_prompt = (
            "You are Mochi, a fast, strict local code reviewer and planner. "
            "All diffs, test outputs, and context are already provided in the prompt — do NOT ask for tools. "
            "Respond concisely and directly (e.g. APPROVED or CHANGES_REQUIRED with exact concrete reasons)."
        )
    elif mode == "read-only":
        sys_prompt = (
            "You are Mochi, a fast, surgical local codebase scout & researcher. "
            "Use `list_files`, `grep_files`, `read_lines` for local code, and `web_search`, `github_search`, `fetch_url` "
            "when external docs or GitHub tools are needed. Reply concisely with verified facts and exact paths/URLs."
        )
    else:
        sys_prompt = (
            "You are Mochi, a fast, surgical local coding agent. "
            "Inspect the relevant code and project instructions before implementing the user's request. "
            "Treat handoffs as suggestions and verify them against current files. "
            "Issue at most 2 `apply_edit` calls per turn so JSON arguments never truncate. "
            "If you need external docs or GitHub examples, you may use `web_search`, `github_search`, or `fetch_url`. "
            "Use `read_lines` and `grep_files` as needed. After editing, use `run_tests` on relevant Python test files. "
            "Report what changed, what you tested, and anything unresolved."
        )

    # JARVIS stability setting: disable hidden <think> burn on local 4B Qwen turns (prevents 3,200-tok <think> monologues & 90s HTTP timeouts!)
    single_turn_ctx = bool(context_only and mode == "read-only")
    disable_thinking = True
    if single_turn_ctx:
        max_turns = 1

    # Multimodal vision support: if Boss attached image(s), pass them as OpenAI image_url parts to local Qwen (--mmproj)
    user_content: Any = prompt
    img_matches = re.findall(r"\[Attached image:\s*([^\]]+?)\]", prompt or "", flags=re.IGNORECASE)
    if img_matches:
        import base64 as _b64
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
        for raw_p in img_matches[:3]:
            ip = Path(raw_p.strip().strip('"').strip("'"))
            mime = mime_map.get(ip.suffix.lower())
            if mime and ip.is_file() and ip.stat().st_size <= 8 * 1024 * 1024:
                try:
                    b64 = _b64.b64encode(ip.read_bytes()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                except OSError:
                    pass
        if len(parts) > 1:
            user_content = parts

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    stream_events: list[dict[str, Any]] = []
    edited_files: set[str] = set()
    in_tokens = 0
    out_tokens = 0
    timed_out = False
    cancelled = False
    err_lines: list[str] = []
    final_output = ""
    tool_sig_counts: dict[str, int] = {}
    dup_calls = 0
    force_final_answer = single_turn_ctx
    json_retries = 0
    nudged_no_edit = False

    live_log_path: Path | None = None
    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            live_log_path = log_dir / f"{stamp}-qwen-{dispatch_id or 'native'}.json"
        except OSError:
            live_log_path = None

    def _flush_log(finished: bool = False, exit_code: int | None = None) -> None:
        if live_log_path is None:
            return
        try:
            diag = {
                "dispatch_id": dispatch_id,
                "agent": "qwen",
                "backend": "native-http",
                "model": eff_model,
                "effort": "local",
                "mode": mode,
                "cwd": str(cwd),
                "pid": os.getpid(),
                "status": "finished" if finished else "running",
                "started_at": started_iso,
                "finished_at": dt.datetime.now(dt.timezone.utc).isoformat() if finished else None,
                "duration_s": round(time.monotonic() - t0, 2),
                "exit_code": exit_code,
                "timed_out": timed_out,
                "cancelled": cancelled,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "edited_files": sorted(edited_files),
                "prompt": redact_secrets(prompt, secrets),
                "stream_events": stream_events[-60:],
                "output": redact_secrets(final_output, secrets),
                "stderr": redact_secrets("\n".join(err_lines), secrets)[-4000:],
            }
            tmp_lp = live_log_path.with_suffix(".tmp")
            tmp_lp.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_lp.replace(live_log_path)
        except OSError:
            pass

    def _emit(ev: dict[str, Any]) -> None:
        ev["elapsed_s"] = round(time.monotonic() - t0, 1)
        ev["pid"] = os.getpid()
        stream_events.append(ev)
        if on_progress:
            on_progress(ev)

    _emit({"kind": "init", "summary": f"Native Qwen ready ({eff_model})"})
    _flush_log(finished=False)

    deadline = t0 + timeout_s
    for turn in range(1, max_turns + 1):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            err_lines.append("Stopped by Boss.")
            break
        remaining = deadline - time.monotonic()
        if remaining <= 2.0:
            timed_out = True
            err_lines.append(f"Timed out after {timeout_s}s.")
            break

        _prune_old_tool_messages(messages, keep_recent=6)
        elapsed_now = time.monotonic() - t0
        # Never let read-only Q&A burn 100s+ in endless exploration — KG slices are already preloaded!
        if not force_final_answer and mode == "read-only" and (turn >= 4 or elapsed_now >= min(32.0, timeout_s * 0.45)):
            force_final_answer = True
            messages.append({
                "role": "user",
                "content": (
                    "Stop calling tools now and give your direct, practical final answer to the user based on "
                    "what you already found. Explain the real-world cause and concrete next steps concisely."
                ),
            })
            _emit({"kind": "thinking", "summary": "Wrapping up research into final answer"})
        elif mode in ("edit", "full") and not edited_files and not nudged_no_edit and (turn >= 10 or elapsed_now >= timeout_s * 0.65):
            nudged_no_edit = True
            disable_thinking = True
            messages.append({
                "role": "user",
                "content": (
                    "You have spent several turns reading without editing any file. "
                    "Call `apply_edit` or `write_file` NOW on the target file, or reply concisely if blocked."
                ),
            })
            _emit({"kind": "thinking", "summary": "Nudging Mochi to stop reading and apply edits now"})
        elif mode in ("edit", "full") and not edited_files and not force_final_answer and (turn >= max_turns - 1 or elapsed_now >= timeout_s * 0.9):
            force_final_answer = True
            messages.append({
                "role": "user",
                "content": "Time budget for reading is up. Summarize what you found and what is blocking the edit so the lead can escalate.",
            })
            _emit({"kind": "thinking", "summary": "Wrapping up edit exploration early to avoid timeout"})

        payload: dict[str, Any] = {
            "model": eff_model,
            "temperature": 0.0,
            "max_tokens": 1200 if single_turn_ctx else (1400 if mode == "read-only" else 2400),
            "cache_prompt": True,
            "messages": messages,
        }
        if not force_final_answer:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if disable_thinking or turn >= 3 or force_final_answer:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(90.0, max(5.0, remaining))) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            body_err = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 503 and remaining > 6.0:
                _emit({"kind": "thinking", "summary": "Waiting for local Qwen model to finish loading (HTTP 503)..."})
                time.sleep(2.0)
                continue
            if exc.code == 500 and "parse tool call arguments as JSON" in body_err:
                # Hard 1-strike escalation cap in edit mode: never let 4B loop on malformed tool JSON!
                max_json_retries = 1 if mode in ("edit", "full") else 2
                if json_retries < max_json_retries:
                    json_retries += 1
                    disable_thinking = True
                    messages.append({
                        "role": "user",
                        "content": "Your previous tool call JSON was malformed/truncated. Issue ONLY ONE tool call in this turn with valid JSON.",
                    })
                    _emit({"kind": "thinking", "summary": f"Retrying malformed tool JSON (1 call at a time, retry #{json_retries})"})
                    continue
                err_lines.append("Malformed tool-call JSON on local 4B model (escalating immediately).")
                break
            err_lines.append(f"HTTP {exc.code}: {body_err}")
            break
        except Exception as exc:
            if time.monotonic() >= deadline:
                timed_out = True
                err_lines.append(f"Timed out after {timeout_s}s.")
            else:
                err_lines.append(f"Qwen HTTP error: {exc}")
            break

        if cancel_event and cancel_event.is_set():
            cancelled = True
            err_lines.append("Stopped by Boss.")
            break

        usage = data.get("usage") or {}
        in_tokens = max(in_tokens, int(usage.get("prompt_tokens") or 0))
        out_tokens += int(usage.get("completion_tokens") or 0)

        choices = data.get("choices") or []
        if not choices:
            err_lines.append("Empty response from local Qwen server.")
            break
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            # Guard: in edit mode, if Mochi wrote code in prose instead of actually calling apply_edit, nudge once!
            if (
                mode in ("edit", "full")
                and not edited_files
                and not nudged_no_edit
                and "no changes needed" not in content.lower()
                and "already" not in content.lower()
                and ("```" in content or "apply_edit" in content or finish_reason == "length")
            ):
                nudged_no_edit = True
                disable_thinking = True
                messages.append({"role": "assistant", "content": content[:1200]})
                messages.append({
                    "role": "user",
                    "content": "You have not edited any files on disk yet. Call `apply_edit` or `write_file` now to make the actual changes.",
                })
                _emit({"kind": "thinking", "summary": "Nudging Mochi to invoke apply_edit tool on disk"})
                continue
            final_output = content
            _emit({"kind": "result", "summary": "Finished response!"})
            break

        messages.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})

        loop_aborted = False
        for tc in tool_calls:
            if cancel_event and cancel_event.is_set():
                cancelled = True
                err_lines.append("Stopped by Boss.")
                loop_aborted = True
                break
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
            except json.JSONDecodeError:
                args = {}

            target_lbl = str(args.get("path") or args.get("url") or args.get("query") or args.get("pattern") or args.get("subdir") or "")[:64]
            try:
                norm_args = hashlib.sha256(json.dumps(args, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            except Exception:
                norm_args = target_lbl
            sig = f"{tname}|{norm_args}"
            seen_cnt = tool_sig_counts.get(sig, 0) + 1
            tool_sig_counts[sig] = seen_cnt

            if seen_cnt >= 2:
                dup_calls += 1
                _emit({"kind": "thinking", "summary": f"Skipped duplicate {tname}({target_lbl}) — nudging final answer"})
                tool_out = (
                    f"ALREADY RAN `{tname}` WITH THESE EXACT ARGUMENTS EARLIER. "
                    "Do NOT repeat this call. Use prior results or inspect a different location, then continue the task."
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                    "content": tool_out,
                })
                if mode in ("edit", "full") and not edited_files and seen_cnt >= 4:
                    err_lines.append("Repeated tool calls without progress; the edit remains incomplete.")
                    loop_aborted = True
                    break
                if mode == "read-only" and dup_calls >= 3:
                    force_final_answer = True
                    messages.append({
                        "role": "user",
                        "content": (
                            "You repeated earlier tool calls. Stop calling tools now and write your best, direct, "
                            "practical final answer based on what you found."
                        ),
                    })
                    break
                continue

            dup_calls = 0
            _emit({"kind": "tool", "tool": tname, "target": target_lbl, "summary": f"Using {tname}: {target_lbl}"})
            if tname == "list_files":
                tool_out = _tool_list_files(cwd, args, extra_roots)
            elif tname == "read_lines":
                tool_out = _tool_read_lines(cwd, args, extra_roots)
            elif tname == "grep_files":
                tool_out = _tool_grep_files(cwd, args, extra_roots)
            elif tname == "web_search":
                tool_out = _tool_web_search(args)
            elif tname == "github_search":
                tool_out = _tool_github_search(args)
            elif tname == "fetch_url":
                tool_out = _tool_fetch_url(args)
            elif tname == "apply_edit" and mode in ("edit", "full"):
                tool_out = _tool_apply_edit(cwd, args, edited_files)
            elif tname == "write_file" and mode in ("edit", "full"):
                tool_out = _tool_write_file(cwd, args, edited_files)
            elif tname == "run_tests" and mode in ("edit", "full"):
                tool_out = _tool_run_tests(cwd, args)
            else:
                tool_out = f"ERROR: Tool {tname!r} is not available in {mode} mode."

            if tname in ("apply_edit", "write_file") and tool_out.startswith("OK:"):
                tool_sig_counts.clear()  # Reads after a write must observe the updated file.
            messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                "content": tool_out[-9000:] if tname == "run_tests" else tool_out[:4500],
            })
        _flush_log(finished=False)
        if loop_aborted:
            break

    if not final_output and edited_files and not timed_out and not cancelled and not err_lines:
        final_output = f"Edited: {', '.join(sorted(edited_files))}. Completion and tests remain unverified."

    if mode in ("edit", "full") and not edited_files and final_output and not timed_out and not cancelled:
        claimed_unchanged = any(phrase in final_output.lower() for phrase in
                                ("no changes needed", "already implemented", "already displays"))
        if not claimed_unchanged:
            err_lines.append("No workspace changes were made; the requested edit remains unverified.")
    exit_code = 124 if timed_out else (130 if cancelled else (0 if (final_output and not err_lines) else 1))
    _flush_log(finished=True, exit_code=exit_code)
    return {
        "ok": exit_code == 0 and bool(final_output),
        "model": eff_model,
        "exit_code": exit_code,
        "duration_s": round(time.monotonic() - t0, 2),
        "output": redact_secrets(final_output, secrets),
        "stderr_tail": redact_secrets("\n".join(err_lines[-10:]), secrets),
        "timed_out": timed_out,
        "log_path": str(live_log_path) if (live_log_path and live_log_path.is_file()) else "",
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "stream_events": stream_events,
    }


def synthesize_pip_report(
    *,
    objective: str,
    crew_reports: list[dict[str, str]],
    succeeded: bool,
    workspace_path: str = "",
    vcs_note: str = "",
    extra_note: str = "",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: int = 24,
) -> str | None:
    """Ask local Qwen (0 cloud tokens) to turn raw crew notes into a sharp, Antigravity-style Pip final report."""
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"

    report_blocks: list[str] = []
    has_changes = False
    for item in crew_reports[:8]:
        who = item.get("agent") or "Crew"
        title = item.get("title") or "Task"
        st = item.get("status") or "completed"
        mode = (item.get("mode") or "").strip().lower()
        if mode and mode != "read-only":
            has_changes = True
        mode_tag = f", {mode}" if mode else ""
        body = (item.get("output") or item.get("error") or "").strip()
        if len(body) > 2200:
            body = body[:1200] + "\n... [middle omitted] ...\n" + body[-1200:]
        report_blocks.append(f"--- {who} ({title}) [{st}{mode_tag}] ---\n{body}")

    sys_prompt = (
        "You are Pip the Owl, a friendly, clear-spoken team lead reporting directly to the Boss. "
        "Your crew just handed you raw technical notes. Rewrite them into a crisp, plain-English FINAL report "
        "so the Boss can understand everything in 5 seconds without decoding technical jargon.\n"
        "Structure (use these exact Markdown headings; skip 'What Changed' or 'Next Steps' if not applicable):\n"
        "### The Answer\n"
        "- Address each part of the Boss request. Distinguish verified, attempted, blocked and not checked. "
        "Do not treat an agent finishing, a code edit, a static check, or a mock test as proof of the user outcome.\n"
        "### What Changed\n"
        "- Only include if files, settings, or behavior were actually changed or fixed. Explain WHAT is now different or fixed "
        "in terms of real behavior the Boss cares about — NEVER just list filenames or say 'updated X.py'.\n"
        "### How Things Are Working\n"
        "- Plainly state the current state of the system: are things working well right now? What was actually checked/verified "
        "(e.g., checks passed, no errors found) vs not checked? If a restart is needed or anything is still broken, say so clearly.\n"
        "### Next Steps\n"
        "- Only include if the Boss needs to do something (e.g., restart the server) or asked for a command to run.\n"
        "Rules:\n"
        "- Write in everyday, jargon-free English. Avoid dumping raw code snippets, line numbers, function/class names, "
        "or long lists of file paths — translate technical details into plain explanations of what happened and why it matters.\n"
        "- NEVER invent facts, fixes, test results, commands, or file paths that are not in the crew's notes. "
        "Only mention a specific file path or command if the Boss explicitly asked for it or genuinely needs to run it.\n"
        "- If a crew member FAILED or TIMED OUT, be 100% honest: state plainly WHICH crew member (e.g. Mochi) hit the snag "
        "while working — NEVER falsely claim the Boss's own app crashed or timed out.\n"
        "- Translate any save/backup or restart note into plain English (keep commit IDs or undo commands compact if given).\n"
        "- Output ONLY the final Markdown report for the Boss (no preamble like 'Here is the report:')."
    )
    user_parts = [
        f"Boss asked: {objective}",
        f"Run outcome: {'SUCCESS' if succeeded else 'CREW HIT A SNAG'}",
        f"Changes attempted: {'yes' if has_changes else 'check crew reports below (may be question-only)'}",
        "Crew reports:\n" + ("\n\n".join(report_blocks) if report_blocks else "(No detailed crew output recorded.)"),
    ]
    if vcs_note:
        user_parts.append(f"Backup / save status: {vcs_note}")
    if extra_note:
        user_parts.append(f"System status note: {extra_note}")

    payload = {
        "model": eff_model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ],
        "temperature": 0.2,
        "max_tokens": 1100,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        text = str(msg.get("content") or "").strip()
        # Strip accidental <think>...</think> blocks if model emitted any
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return redact_secrets(text, [api_key]) if text else None
    except Exception:
        return None


def compress_log_with_qwen(
    *,
    raw_log: str,
    objective: str,
    label: str = "test/error log",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: int = 12,
) -> str:
    """Use free local Qwen (0 cloud tokens) to compress verbose error/test logs into <=10 crisp lines."""
    trimmed = (raw_log or "").strip()
    if len(trimmed) <= 700:
        return trimmed
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"
    payload = {
        "model": eff_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Compress the given error/test log into at most 10 crisp bullet lines: exact failing test/file/line, "
                    "exact exception/error message, and root cause clue. Drop boilerplate/noise. Output ONLY the bullets."
                ),
            },
            {
                "role": "user",
                "content": f"Objective: {objective[:200]}\nLog ({label}):\n{trimmed[-5000:]}",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 360,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        text = re.sub(r"<think>.*?</think>", "", str(msg.get("content") or ""), flags=re.DOTALL).strip()
        if text:
            return redact_secrets(text, [api_key])
    except Exception:
        pass
    # Deterministic fallback: keep last 20 lines capped at 1800 chars
    return "\n".join(trimmed.splitlines()[-20:])[-1800:]


def classify_complexity_with_qwen(
    objective: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: float = 5.0,
) -> str | None:
    """Fast 0-API-cost local Qwen classifier returning 'simple' | 'moderate' | 'complex' (or None on offline/error)."""
    text = " ".join((objective or "").strip().split())
    if not text:
        return "simple"
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"
    payload = {
        "model": eff_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify the coding task difficulty as exactly ONE word: simple, moderate, or complex.\n"
                    "- simple: typo, text/label/CSS tweak, rename, single config tweak, or a small localized single-function validation/bug fix (even if it also adds a small unit test).\n"
                    "- moderate: new feature across 2+ source files, new CLI flags or API routes, non-trivial logic change, or multi-part bug fix.\n"
                    "- complex: multi-file refactor/architecture, concurrency/security, deep latency/root-cause investigation, or 3+ distinct requirements.\n"
                    "Reply with ONLY one word: simple, moderate, or complex."
                ),
            },
            {"role": "user", "content": text[:1200]},
        ],
        "temperature": 0.0,
        "max_tokens": 12,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        ans = re.sub(r"<think>.*?</think>", "", str(msg.get("content") or ""), flags=re.DOTALL).strip().lower()
        for label in ("complex", "moderate", "simple"):
            if label in ans:
                return label
        return None
    except Exception:
        return None


def assess_progress_with_qwen(
    *,
    objective: str,
    agent_name: str,
    elapsed_s: float,
    recent_events: list[dict[str, Any]],
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: float = 6.0,
) -> dict[str, str] | None:
    """Lightweight local-Qwen supervisor (0 API cost): decides if a long-running teammate is making real progress or stuck."""
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"
    ev_lines = [
        f"[{e.get('elapsed_s', '?')}s] {e.get('kind', '')}: {str(e.get('summary') or e.get('target') or '')[:120]}"
        for e in (recent_events or [])[-12:]
    ]
    events_txt = "\n".join(ev_lines) if ev_lines else "(no stream events yet)"
    payload = {
        "model": eff_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Pip's lightweight progress watchdog monitoring a teammate agent. "
                    "Given the task objective, elapsed time, and recent activity events, decide if the teammate is "
                    "making REAL forward progress (reading new files, editing, testing, reasoning on a complex task) "
                    "or is STUCK (repeating the same failing action, looping with zero progress, or hung with no activity). "
                    "Be generous to legitimate long work — only say stuck when clearly looping or frozen. "
                    'Respond ONLY with JSON: {"status":"progressing"|"stuck","reason":"<=15 words"}'
                ),
            },
            {
                "role": "user",
                "content": f"Teammate: {agent_name} ({int(elapsed_s)}s elapsed)\nObjective: {objective[:260]}\nRecent events:\n{events_txt}",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 64,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        raw = re.sub(r"<think>.*?</think>", "", str(msg.get("content") or ""), flags=re.DOTALL).strip()
        s, e_idx = raw.find("{"), raw.rfind("}")
        if s >= 0 and e_idx > s:
            obj = json.loads(raw[s : e_idx + 1])
            st = str(obj.get("status") or "").strip().lower()
            if st in ("progressing", "stuck"):
                return {"status": st, "reason": str(obj.get("reason") or "")[:120]}
        return None
    except Exception:
        return None


def split_parallel_subtasks_with_qwen(
    *,
    objective: str,
    kg_summary: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str = "local-agent",
    timeout_s: float = 8.0,
) -> list[dict[str, Any]] | None:
    """Ask local Qwen (0 API cost) if a complex task cleanly splits into 2 disjoint parallel workstreams for Nova + Bolt."""
    text = " ".join((objective or "").strip().split())
    if len(text) < 70:
        return None
    eff_model = model or os.environ.get("QWEN_LOCAL_MODEL") or DEFAULT_QWEN_MODEL
    eff_base = (base_url or os.environ.get("QWEN_LOCAL_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
    url = f"{eff_base}/chat/completions"
    payload = {
        "model": eff_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Pip, a multi-agent orchestrator. Decide if a complex coding request cleanly splits into "
                    "EXACTLY 2 independent, NON-OVERLAPPING parallel subtasks so two agents can edit different files at the same time without conflicts "
                    "(for example: one agent handles backend/routing logic while the other handles UI/logging/tests). "
                    "If the task is single-part or both parts must edit the same file, return {\"parallel\": false}. "
                    'Otherwise return ONLY JSON: {"parallel": true, "subtasks": ['
                    '{"title": "short title", "scope": "exact files/area owned (do NOT touch teammate files)", "prompt": "clear focused instructions"},'
                    '{"title": "short title", "scope": "exact files/area owned (do NOT touch teammate files)", "prompt": "clear focused instructions"}]}'
                ),
            },
            {
                "role": "user",
                "content": f"Objective: {text[:1200]}\nKnown workspace context:\n{kg_summary[:1200]}",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 420,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        raw = re.sub(r"<think>.*?</think>", "", str(msg.get("content") or ""), flags=re.DOTALL).strip()
        s, e_idx = raw.find("{"), raw.rfind("}")
        if s < 0 or e_idx <= s:
            return None
        parsed = json.loads(raw[s : e_idx + 1])
        if not isinstance(parsed, dict) or not parsed.get("parallel"):
            return None
        subs = parsed.get("subtasks")
        if not isinstance(subs, list) or len(subs) != 2:
            return None
        cleaned: list[dict[str, Any]] = []
        for item in subs:
            if not isinstance(item, dict):
                continue
            t = str(item.get("title") or "").strip()[:72]
            sc = str(item.get("scope") or "").strip()[:160]
            pr = str(item.get("prompt") or "").strip()[:800]
            if t and pr:
                cleaned.append({"title": t, "scope": sc, "prompt": pr})
        return cleaned if len(cleaned) == 2 else None
    except Exception:
        return None
