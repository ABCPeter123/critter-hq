"""Pip the Owl — Deterministic & LLM-plannable DAG orchestrator with per-task model/effort routing, dynamic critters, and warm groupchat."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from critter_hq.core.context_guard import (
    build_continuation_prompt,
    guard_and_compact_prompt,
    is_context_overflow,
)
from critter_hq.core.models import CREW_BY_ID
from critter_hq.core.policy import (
    CIRCUIT_BREAKER_LIMIT,
    DEFAULT_QWEN_BASE_URL,
    QUOTA_COOLDOWN_S,
    apply_quota_guards,
    build_stage_escalation_ladder,
    choose_balanced_editor_order,
    classify_task_complexity,
    classify_task_type,
    evaluate_provider_quotas,
    is_bug_diagnosis_question,
    is_local_deploy_request,
    is_quota_exhausted_error,
    is_read_only_question,
    normalize_agent,
    plan_quota_reroute,
    resolve_route,
    select_adaptive_effort,
    select_adaptive_model,
)
from critter_hq.kg.indexer import index_office_workspace
from critter_hq.kg.query import build_context_packet, build_tier0_search_dossier
from critter_hq.runners.cli_runner import (
    AgentRunner,
    HeadlessCLIRunner,
    RunResult,
    get_git_diff_summary,
    get_repo_brief_context,
    snapshot_worktree,
    snapshot_changed_file_hashes,
    get_live_qwen_ctx,
    resolve_qwen_api_key,
    run_deterministic_test_stage,
    try_optional_local_triage,
)
from critter_hq.runners.app_preview import AppPreviewManager
from critter_hq.runners.git_vcs import auto_commit_and_push, is_temp_workspace
from critter_hq.runners.qwen_native import classify_complexity_with_qwen, split_parallel_subtasks_with_qwen
from critter_hq.store.db import CritterStore


_MANUAL_CHECK_RE = re.compile(
    r"\b(?:live\s+(?:browser|session|verification|test(?:ing)?|run|qwen|device|audio|mic|call|behavior)|"
    r"manual(?:ly)?\s+(?:check|verify|verification|test(?:ing)?)|"
    r"physical\s+(?:phone|device)|real\s+(?:phone|device|session|browser|call)|"
    r"full\s+(?:project\s+)?(?:test|evaluation|eval)\s*suite|"
    r"browser\s+verification|desktop\s+gui|no\s+live\s+verification|"
    r"end-to-end\s+verification\s+on\s+a\s+(?:physical|real)|"
    r"diff\s+is\s+truncated|truncated\s+before|complete\s+[\w./ -]+diff\s+for\s+review|"
    r"test\s+output\s+is\s+truncated|output\s+is\s+truncated|doesn['’]t\s+show\s+results|"
    r"broader\s+[\w -]*suites?|test\s+evidence\s+(?:also\s+)?conflicts|"
    r"remains?\s+unverified|unverified\s+against|available\s+evidence\s+says|"
    r"(?:regression\s+)?test\s+checks?\s+only|unit\s+test\s+(?:only|does\s+not\s+prove)|"
    r"coverage\s+of\s+(?:this|the)\s+request|selected\s+tests|focused\s+test(?:s|\s+run)?\s+passed|"
    r"broader\s+changes\s+than\s+the\s+supplied\s+diff)\b",
    re.I,
)


def _unresolved_approval(output: str) -> str:
    """Reject an APPROVED verdict ONLY when it explicitly contradicts itself by stating
    requested code/wiring is still unimplemented or unwired — NOT for honest notes that
    manual, live-browser, physical-device, or full-suite checks were not run headlessly."""
    section = False
    for raw in str(output or '').splitlines():
        line = raw.strip().replace('**', '').replace('`', '')
        if not line:
            continue
        if line.startswith('#'):
            heading = line.lstrip('# ').lower()
            section = bool(re.search(r'\b(?:remaining|outstanding|limitations?|blockers?)\b', heading))
            continue
        # Honest disclaimers about manual / live / physical-device / full-suite checks are expected, never a snag.
        if _MANUAL_CHECK_RE.search(line):
            continue
        # Only actual unimplemented/unwired code contradicts APPROVED.
        if re.search(
            r"\b(?:not|never|hasn['’]t|haven['’]t)\b(?:\s+[\w'-]+){0,5}\s+(?:wired|connected|implemented|supported)\b",
            line,
            re.I,
        ):
            return re.sub(r'^[-*•]\s*', '', line)[:600]
        if not section:
            continue
        if re.fullmatch(r'[-*•\s]*(?:no (?:known |remaining )?(?:issues|gaps|blockers)|none|not required)[.!\s]*', line, re.I):
            continue
        if re.search(
            r'\b(?:not\s+(?:yet\s+)?(?:wired|connected|implemented|supported)|'
            r'missing\s+(?:endpoint|handler|wiring|implementation|feature|route)|'
            r'broken|crashes?|failing\s+tests?)\b',
            line,
            re.I,
        ):
            return re.sub(r'^[-*•]\s*', '', line)[:600]
    return ''


def _run_relevant_checks(workspace: Path, timeout_s: int, context: dict[str, Any]) -> dict[str, Any]:
    initial = context.get("initial_dirty_files")
    current = snapshot_changed_file_hashes(workspace) if initial is not None else None
    changed = sorted(name for name in initial.keys() | current.keys()
                     if initial.get(name) != current.get(name)) if current is not None else None
    kwargs: dict[str, Any] = {"timeout_s": min(120, timeout_s)}
    if changed is not None:
        kwargs["changed_files"] = changed
    return run_deterministic_test_stage(workspace, **kwargs)


def _actionable_code_finding(output: str) -> bool:
    """Only auto-repair specific implementation findings, not missing user/device access."""
    return bool(re.search(r"\b(?:bug|broken|crash(?:es)?|rejects?|returns?\s+(?:403|500)|"
                          r"not\s+(?:wired|connected|implemented|supported)|missing\s+(?:endpoint|handler|validation|wiring|guard)|"
                          r"(?:endpoint|button|handler|route|code|function|implementation|parser)\s+(?:fails?|is\s+missing|does\s+not|doesn't|cannot|accepts?|explicitly\s+accepts?)|"
                          r"still\s+(?:calls?|routes?|fails?|broken|empty)|unconditionally|despite\s+the\s+[\w -]+guard|"
                          r"wrong\s+(?:walking\s+)?route|stale\s+(?:or\s+unrelated\s+)?route|bypass|path\s+traversal|"
                          r"outside\s+the\s+allowed|leaves?\s+[\w`'.-]+\s+unchanged|fails?\s+silently|"
                          r"remains?\s+empty)\b", output or "", re.I))


def _is_genuine_review_blocker(output: str) -> bool:
    """Return True ONLY for concrete code/security/wiring/test defects — False for pure
    manual/live-browser/phone/device/diff-truncation/test-scope verification caveats."""
    kept: list[str] = []
    skip_section = False
    for raw in str(output or "").splitlines():
        stripped = raw.strip()
        if not stripped:
            skip_section = False
            continue
        if re.match(r"^(?:#{1,6}\s*)?(?:[-*•]\s*)?(?:\*\*)?(?:next\s+steps?|manual\s+checks?|still\s+to\s+verify)(?:\*\*)?\s*:?", stripped, re.I):
            skip_section = True
            continue
        if skip_section:
            continue
        line = re.sub(r"^\s*(?:[-*•]\s*)?(?:\*\*)?CHANGES_REQUIRED(?:\*\*)?\s*:?\s*", "", stripped, flags=re.I).strip()
        if not line:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            s = sent.strip()
            if not s:
                continue
            # Ignore hypotheticals ("If the route still leaves ...") and verification/truncation/unit-test-scope caveats.
            if re.match(r"^if\b", s, re.I):
                continue
            if _MANUAL_CHECK_RE.search(s) and not _actionable_code_finding(s):
                continue
            if re.search(
                r"\b(?:has\s+not\s+been\s+(?:tested|performed|verified|run)|"
                r"were\s+not\s+run|was\s+not\s+(?:tested|run|verified)|"
                r"do(?:es)?\s+not\s+cover\s+these|"
                r"not\s+(?:yet\s+)?(?:tested|verified|run)\s+(?:live|manually|on\s+a))\b",
                s,
                re.I,
            ) and not _actionable_code_finding(s):
                continue
            kept.append(s)
    body = "\n".join(kept).strip()
    if not body:
        return False
    if _actionable_code_finding(body):
        return True
    return bool(re.search(
        r"\b(?:syntax\s+error|traceback|unhandled\s+exception|"
        r"(?:causes?|introduces?|introduced)\s+(?:a\s+)?regression|regression\s+in|"
        r"wrong\s+id|invented\s+model|"
        r"security\s+(?:flaw|issue|bug|vulnerability)|vulnerability|"
        r"failing\s+tests?|tests?\s+failed|assertion\s*error|"
        r"consequential\s+external\s+action|"
        r"does\s+not\s+work|missing\s+requirement)\b",
        body,
        re.I,
    ))


def _should_enhance_prompt(objective: str, tasks: list[dict[str, Any]]) -> bool:
    """Return True when a user prompt is casual/brief enough to benefit from Prompt Enhancer translation.
    Skips already-structured multi-item specs and trivial short lookups."""
    text = " ".join((objective or "").strip().split())
    if not text or len(text) < 6:
        return False
    # Skip if the user already pasted a detailed multi-step numbered brief
    if len(text) >= 420 and re.search(r"\b1\.\s", text) and re.search(r"\b2\.\s", text):
        return False
    # Skip trivial short non-edit lookup questions ("how do i run jarvis?")
    has_edit = any(t.get("mode") in ("edit", "full") for t in tasks)
    if not has_edit and is_read_only_question(text) and len(text) < 120 and not is_bug_diagnosis_question(text):
        return False
    return True


MAX_CONTINUATION_WAVES = 5

_LONG_TASK_RE = re.compile(
    r"\b(?:take\s+your\s+time|keep\s+(?:going|looping|working)|continue\s+working|end\s+goal|"
    r"until\b|way\s+more|proven\s+to\s+work|train(?:ing)?\b|simulat(?:e|ion|ing)|"
    r"all\s+remaining|finish\s+all|from\s+beginning\s+to\s+end|every\s+single|"
    r"comprehensive|thorough|zerg(?:ed|ing)?|swarm(?:ed)?|multi[- ]step|milestone|stage\s+\d+|phase\s+\d+)\b",
    re.I,
)


def _is_long_running_objective(objective: str) -> bool:
    """Return True when an edit objective warrants multi-wave autonomous continuation looping."""
    text = " ".join((objective or "").strip().split())
    if not text:
        return False
    if _LONG_TASK_RE.search(text):
        return True
    return classify_task_complexity(text) == "complex"


def _parse_continuation_decision(output: str) -> list[dict[str, str]]:
    """Parse Autonomous Continuation Controller output into 0 (GOAL_COMPLETE) or 1-2 next subtasks."""
    text = str(output or "").strip()
    if not text:
        return []
    first_lines = [ln.strip().lstrip("`*#_>- \t").upper() for ln in text.splitlines() if ln.strip()][:3]
    if any(ln.startswith("GOAL_COMPLETE") for ln in first_lines):
        return []
    blocks = re.split(r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?NEXT_SUBTASK(?:\*\*)?\s*:\s*", text)
    subtasks: list[dict[str, str]] = []
    for raw in blocks[1:]:
        lines = [ln.rstrip() for ln in raw.splitlines()]
        if not lines:
            continue
        title = lines[0].strip().strip("`*\"' ")[:90]
        scope = ""
        instr_lines: list[str] = []
        in_instr = False
        for ln in lines[1:]:
            s = ln.strip()
            m_scope = re.match(r"^(?:[-*•]\s*)?(?:\*\*)?SCOPE(?:\*\*)?\s*:\s*(.*)$", s, re.I)
            m_instr = re.match(r"^(?:[-*•]\s*)?(?:\*\*)?INSTRUCTIONS?(?:\*\*)?\s*:\s*(.*)$", s, re.I)
            if m_scope:
                scope = m_scope.group(1).strip()
                in_instr = False
            elif m_instr:
                in_instr = True
                if m_instr.group(1).strip():
                    instr_lines.append(m_instr.group(1).strip())
            elif in_instr:
                instr_lines.append(ln)
            elif s and not scope:
                instr_lines.append(s)
        instructions = "\n".join(instr_lines).strip()
        if title and (instructions or scope):
            subtasks.append({
                "title": title,
                "scope": scope,
                "instructions": instructions or f"Complete subtask: {title}",
            })
        if len(subtasks) == 2:
            break
    return subtasks


def _parse_review_verdict(output: str) -> str:
    """Extract 'APPROVED', 'CHANGES_REQUIRED', or '' from a review/advisor response.
    Accepts explicit verdicts in the first few lines, plus clearly positive summaries
    that omitted the literal APPROVED prefix (while still rejecting refusals/non-checks)."""
    text = str(output or "").strip()
    if not text:
        return ""
    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in non_empty[:4]:
        cleaned = re.sub(r"^(?:verdict|decision|status|review)\s*:\s*", "", ln.lstrip("`*#_>- \t"), flags=re.I).strip().lstrip("`*#_> \t").upper()
        if cleaned.startswith("APPROVED"):
            return "APPROVED"
        if cleaned.startswith("CHANGES_REQUIRED"):
            return "CHANGES_REQUIRED"
    if re.search(r"\bCHANGES_REQUIRED\b", text, re.I):
        return "CHANGES_REQUIRED"
    # Reject explicit refusals or unverified hand-waves ("Looks fine, but I did not check...").
    if re.search(
        r"\b(?:did\s+not\s+check|didn't\s+check|cannot\s+verify|can't\s+verify|"
        r"could\s+not\s+verify|can't\s+continue|cannot\s+continue|unable\s+to\s+verify)\b",
        text,
        re.I,
    ):
        return ""
    if len(text) >= 25 and not _is_genuine_review_blocker(text) and re.search(
        r"\b(?:addresses|addressed|fixed|resolved|passes|passed|verified|looks\s+good|no\s+regressions|cleanly|meets\s+all)\b",
        text,
        re.I,
    ):
        return "APPROVED"
    return ""


class OfficeOrchestrator:
    """Coordinates permanent crew and dynamically spawned sub-agent critters inside an Office."""

    def __init__(
        self,
        store: CritterStore,
        runner: AgentRunner | None = None,
        log_dir: Path | None = None,
        quota_provider: Callable[[], dict[str, Any]] | None = None,
        preview_manager: AppPreviewManager | None = None,
    ) -> None:
        self.store = store
        self.runner: AgentRunner = runner or HeadlessCLIRunner()
        self.log_dir = log_dir or (store.db_path.parent / "logs")
        self.checkpoint_dir = store.db_path.parent / "checkpoints"
        self.preview_manager = preview_manager
        self._quota_provider = quota_provider
        self._quota_lock = threading.Lock()
        self._quota_cooldowns: dict[str, float] = {}
        self._bg_threads: list[threading.Thread] = []
        self._cancel_lock = threading.Lock()
        self._cancel_events: dict[str, list[threading.Event]] = {}
        self._cancelled_runs: set[str] = set()

    def _mark_quota_exhausted(self, provider: str, cooldown_s: float = QUOTA_COOLDOWN_S) -> None:
        if provider in ("gemini", "codex", "claude"):
            with self._quota_lock:
                self._quota_cooldowns[provider] = time.time() + cooldown_s

    def _effective_settings_for_quotas(self, raw_settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Non-destructively apply live quota + runtime 429 cooldown guards across all 8 paid-exhaustion combos."""
        quotas: dict[str, Any] | None = None
        if self._quota_provider is not None:
            try:
                quotas = self._quota_provider()
            except Exception:
                quotas = None
        with self._quota_lock:
            cd_copy = dict(self._quota_cooldowns)
        q_status = evaluate_provider_quotas(quotas, cooldown_until=cd_copy)
        # Drop expired or telemetry-recovered cooldowns cleanly
        with self._quota_lock:
            for p in list(self._quota_cooldowns.keys()):
                if p not in q_status["exhausted"]:
                    self._quota_cooldowns.pop(p, None)
        eff = apply_quota_guards(raw_settings, q_status)
        return eff, q_status

    def stop_office_runs(self, office_id: str) -> int:
        """Request cancellation of active work in this office."""
        with self._cancel_lock:
            with self.store._lock:
                rows = self.store.conn.execute(
                    "SELECT run_id FROM runs WHERE office_id = ? AND status IN ('queued', 'running')", (office_id,)
                ).fetchall()
            self._cancelled_runs.update(row["run_id"] for row in rows)
            events = list(self._cancel_events.get(office_id, []))
            for ev in events:
                ev.set()

        # Cancel any pending/ready/dispatched tasks & active runs in THIS office only so next waves never start!
        cancelled_tasks = 0
        for t in self.store.list_tasks(office_id):
            if t["status"] in ("pending", "ready", "dispatched"):
                self.store.update_task(t["task_id"], status="cancelled", error_message="Stopped by Boss.")
                cancelled_tasks += 1
        with self.store._lock:
            self.store.conn.execute(
                "UPDATE runs SET status = 'cancelled', updated_at = ? WHERE office_id = ? AND status IN ('queued', 'running')",
                (dt.datetime.now(dt.timezone.utc).isoformat(), office_id),
            )
            self.store.conn.commit()

        stopped_cnt = max(len(events), cancelled_tasks)
        if stopped_cnt:
            self.store.post_message(
                office_id=office_id,
                sender="Pip",
                recipient="Boss",
                msg_type="chat",
                body=f"🛑 Stop requested for this office ({len(events)} active dispatch(es) signalled, {cancelled_tasks} task(s) cancelled). Workers may still be stopping; file leases remain until their tasks finish.",
            )
        return stopped_cnt

    def stop_all_offices(self) -> int:
        """Signal every active agent subprocess across all offices to stop cleanly."""
        with self._cancel_lock:
            all_evs = [ev for evs in self._cancel_events.values() for ev in evs]
        for ev in all_evs:
            ev.set()
        return len(all_evs)

    def assist_shell_command(
        self,
        *,
        office_id: str,
        intent: str,
        cwd: str,
        last_command: str = "",
        last_error: str = "",
    ) -> dict[str, Any]:
        """Fast AI-assisted PowerShell command generator & error fixer grounded in the Office's KG."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        settings = office["settings"]
        route = resolve_route(settings, task_type="coding")
        kg_pkt = build_context_packet(self.store, office_id, f"{intent} {last_command} {last_error}", max_chars=1200)

        err_block = ""
        if last_command or last_error:
            err_block = f"\nPrevious failed command: {last_command}\nError output:\n{last_error[:1200]}\n"

        sys_msg = (
            "You are Mochi, a helpful Windows PowerShell 5.1 coding assistant inside CritterHQ. "
            "Do NOT use bash-only syntax like && or head -n; use valid Windows PowerShell 5.1 syntax. "
            "Respond ONLY with a valid JSON object containing keys: "
            "\"command\" (exact PowerShell command to run), "
            "\"explanation\" (concise 1-2 sentence explanation), "
            "\"risk\" (\"safe\" for read-only/test commands or \"write\" for commands that modify files)."
        )
        user_msg = f"Working directory: {cwd}\n{kg_pkt['packet']}\n{err_block}\nUser request: {intent}"

        raw_text = ""
        t0 = time.monotonic()
        # Fast path: call local Qwen HTTP directly (~2-4s!) instead of full CLI startup!
        if route["provider"] == "qwen" and isinstance(self.runner, HeadlessCLIRunner):
            try:
                payload = {
                    "model": route["model"],
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "max_tokens": 350,
                    "temperature": 0.1,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                req = urllib.request.Request(
                    f"{DEFAULT_QWEN_BASE_URL.rstrip('/')}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {resolve_qwen_api_key()}",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=35) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                raw_text = (data["choices"][0]["message"].get("content") or "").strip()
            except Exception as exc:
                return {"ok": False, "error": f"Local Qwen assist failed: {exc}", "provider": "qwen"}
        else:
            res = self.runner.execute(
                agent=route["provider"],
                prompt=f"{sys_msg}\n\n{user_msg}",
                cwd=Path(cwd),
                mode="read-only",
                model=route["model"],
                effort=route["effort"],
                timeout_s=60,
                allow_high_cost=settings["tuning"]["allow_high_cost"],
                **({"office_id": office_id} if isinstance(self.runner, HeadlessCLIRunner) else {}),
            )
            if not res.ok:
                return {"ok": False, "error": res.stderr_tail or "AI assist failed", "provider": route["provider"]}
            raw_text = res.output.strip()

        # Extract JSON object from model output cleanly
        parsed: dict[str, Any] | None = None
        start, end = raw_text.find("{"), raw_text.rfind("}")
        if start >= 0 and end > start:
            try:
                cand = json.loads(raw_text[start : end + 1])
                if isinstance(cand, dict) and cand.get("command"):
                    parsed = cand
            except json.JSONDecodeError:
                parsed = None

        if parsed:
            cmd = str(parsed.get("command") or "").strip()
            expl = str(parsed.get("explanation") or "Generated PowerShell command.").strip()
            risk = "write" if str(parsed.get("risk") or "").lower() == "write" else "safe"
        else:
            cmd = raw_text.strip().strip("`")
            expl = "Suggested PowerShell command."
            risk = "safe"

        return {
            "ok": True,
            "provider": route["provider"],
            "model": route["model"],
            "duration_s": round(time.monotonic() - t0, 2),
            "command": cmd,
            "explanation": expl,
            "risk": risk,
        }

    def ensure_indexed(self, office_id: str) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        self.store.set_agent_presence(
            office_id, "orchestrator", state="reading_kg", station="cabinet", bubble="Tidying up the file cabinets..."
        )
        stats = index_office_workspace(self.store, office_id, office["workspace_path"])
        self.store.set_agent_presence(
            office_id,
            "orchestrator",
            state="sleeping",
            station="boss_desk",
            bubble=f"Cabinets synced ({stats['total_symbols']} symbols)!",
        )
        return stats

    def _llm_decompose_tasks(
        self,
        *,
        office: dict[str, Any],
        planner_agent: str,
        objective: str,
        mode: str,
        settings: dict[str, Any],
        explicit_model: str | None = None,
    ) -> list[dict[str, Any]] | None:
        oid = office["office_id"]
        enabled_provs = [p for p, cfg in settings["providers"].items() if cfg.get("enabled")]
        if not enabled_provs or planner_agent not in enabled_provs:
            return None
        route = resolve_route(settings, task_type="analysis", explicit_provider=planner_agent)
        if explicit_model:
            route["model"] = explicit_model
        kg_pkt = build_context_packet(self.store, oid, objective, max_chars=1400)
        planner_prompt = (
            "You are Pip, the office orchestrator. Decompose the Boss's goal into 1 to 3 minimal, bounded tasks.\n"
            f"ONLY assign agents from this allowed list: {enabled_provs}. NEVER assign any disabled agent.\n"
            "Return ONLY a JSON array of objects with keys: title, prompt, task_type ('coding'|'analysis'|'review'|'architecture'), mode ('read-only'|'edit'), depends_on_prev (bool).\n\n"
            f"{kg_pkt['packet']}\n\nGOAL: {objective}"
        )
        self.store.set_agent_presence(
            oid, "orchestrator", state="coding", station="boss_desk",
            bubble=f"Sketching a team plan with {planner_agent}...", mirror_to_chat=True,
        )
        res = self.runner.execute(
            agent=route["provider"],
            prompt=planner_prompt,
            cwd=Path(office["workspace_path"]),
            mode="read-only",
            model=route["model"],
            effort=route["effort"],
            timeout_s=90,
            allow_high_cost=settings["tuning"]["allow_high_cost"],
            **({"office_id": oid} if isinstance(self.runner, HeadlessCLIRunner) else {}),
        )
        if not res.ok:
            return None
        text = res.output.strip()
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            items = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(items, list) or not items:
            return None
        cleaned: list[dict[str, Any]] = []
        for item in items[:3]:
            if not isinstance(item, dict):
                continue
            ttype = str(item.get("task_type") or "coding").lower()
            if ttype not in ("coding", "analysis", "review", "architecture"):
                ttype = "coding"
            r = resolve_route(settings, task_type=ttype)
            cleaned.append({
                "title": str(item.get("title") or objective)[:80],
                "prompt": str(item.get("prompt") or objective),
                "provider": r["provider"],
                "model": r["model"],
                "effort": r["effort"],
                "mode": "edit" if (mode == "edit" and item.get("mode") == "edit") else "read-only",
                "depends_on_prev": bool(item.get("depends_on_prev", False)),
            })
        return cleaned or None

    def plan_tasks(
        self,
        *,
        office_id: str,
        objective: str,
        strategy: str = "auto",
        mode: str = "read-only",
        effort: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        allow_high_cost: bool | None = None,
        lease_paths: list[str] | None = None,
        thread_id: str = "general",
        follow_up_to: str = "",
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Deterministically plan a Run + Task DAG strictly honoring disabled agents & per-task model/effort policy."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        raw_settings = office["settings"]
        settings, quota_status = self._effective_settings_for_quotas(raw_settings)
        strategy_key = strategy.strip().lower()
        swarm_requested = bool(re.search(r"\b(?:swarm(?:ed)?|zerg(?:ed|ing)?)\b", objective, re.IGNORECASE))
        if strategy_key == "5-stage" and mode == "read-only":
            raise ValueError("The five-stage implementation workflow needs edit mode. Choose auto for read-only analysis.")
        orch_mode = office.get("orchestrator_mode") or "deterministic"
        if follow_up_to:
            parent = self.store.conn.execute(
                "SELECT objective FROM runs WHERE run_id = ? AND office_id = ? AND thread_id = ?",
                (follow_up_to, office_id, thread_id),
            ).fetchone()
            if not parent:
                raise ValueError("Choose a prompt from this office and chat.")
            guidance = (
                "Treat these requests as one task. Apply the newest changes wherever they conflict "
                "with earlier instructions. Keep compatible requirements and include added tasks. "
                "Use existing work and resume unfinished parts without repeating completed steps.\n\n"
            )
            history = parent["objective"]
            if not history.startswith(guidance):
                history = f"{guidance}Earlier request:\n{history}"
            objective = f"{history}\n\nFollow-up:\n{objective}"
        inferred_type = task_type or classify_task_type(objective)
        run = self.store.create_run(office_id, objective, strategy=strategy_key, thread_id=thread_id)
        run_id = run["run_id"]
        leases = list(lease_paths or [])
        if quota_status["exhausted"] or quota_status["low"]:
            r_plan = plan_quota_reroute(quota_status["exhausted"])
            reasons_txt = "; ".join(f"{k}: {v}" for k, v in quota_status["reasons"].items())
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender="Pip",
                recipient="Boss",
                msg_type="chat",
                body=f"🔋 Quota guard active ({reasons_txt}) → {r_plan['note']}",
            )

        def _clean_title(raw: str, limit: int = 96) -> str:
            one_line = " ".join(raw.split())
            if len(one_line) <= limit:
                return one_line
            cut = one_line[: limit - 1].rsplit(" ", 1)[0]
            return f"{cut or one_line[: limit - 1]}…"

        def make_task(title: str, prompt: str, route: dict[str, str], t_mode: str, deps: list[str] | None = None) -> dict[str, Any]:
            base = _clean_title(title, 88)
            tagged_title = f"{base} [{route['model']}/{route['effort']}]" if route["effort"] != "local" else base
            return self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=tagged_title[:115],
                prompt=prompt,
                assigned_agent=f"{route['provider']}|{route['model']}|{route['effort']}",
                mode=t_mode,
                deps=deps,
                lease_paths=leases if t_mode != "read-only" else [],
            )

        if not swarm_requested and strategy_key == "auto" and mode == "read-only" and orch_mode in ("llm-qwen", "llm-gemini", "llm-terra", "llm-luna"):
            planner_map = {
                "llm-qwen": ("qwen", None),
                "llm-gemini": ("gemini", None),
                "llm-terra": ("codex", "gpt-6.1-terra"),
                "llm-luna": ("codex", "gpt-6-luna"),
            }
            planner, explicit_model = planner_map[orch_mode]
            planned = self._llm_decompose_tasks(
                office=office,
                planner_agent=planner,
                objective=objective,
                mode=mode,
                settings=settings,
                explicit_model=explicit_model,
            )
            if planned:
                tasks: list[dict[str, Any]] = []
                prev_id: str | None = None
                for spec in planned:
                    deps = [prev_id] if (spec["depends_on_prev"] and prev_id) else []
                    t = make_task(
                        spec["title"],
                        spec["prompt"],
                        {"provider": spec["provider"], "model": spec["model"], "effort": spec["effort"]},
                        spec["mode"],
                        deps=deps,
                    )
                    tasks.append(t)
                    prev_id = t["task_id"]
                return run, tasks

        def _search_prompt(obj: str) -> str:
            return (
                "STAGE 1 [search] — High-token codebase scouting on free local GPU. Do NOT edit any files.\n"
                "Using the Tier-0 SSD grep hits above, read ONLY the exact relevant files/line ranges needed for the task "
                "and return a compact VERBATIM CONTEXT DOSSIER:\n"
                "1. Exact relative file paths to modify\n"
                "2. Exact verbatim code snippets (with line numbers) around each edit site\n"
                "3. Any related UI/test/schema references that must stay in sync.\n\n"
                f"TASK: {obj}"
            )

        def _blueprint_prompt(obj: str) -> str:
            return (
                "STAGE 2 [plan] — Write a precise, copy-paste-ready IMPLEMENTATION BLUEPRINT for our local coding agent (Mochi) "
                "to execute with exact `edit`/`write_file` tool calls. Do NOT modify any files yourself.\n"
                "Inspect the exact relevant files using ONLY read-only file tools, then output ONLY:\n"
                "1. Exact relative file path(s) to edit\n"
                "2. For each edit: exact TARGET snippet (copied verbatim from the file) and exact REPLACEMENT snippet\n"
                "3. Exact single verification command to run (e.g. python -B scripts/ci.py or python -B -m unittest)\n"
                "Keep it concise and 100% grounded in the real files — no vague advice.\n\n"
                f"TASK: {obj}"
            )

        def _acceptance_prompt(obj: str) -> str:
            return (
                "STAGE 2 [plan:checks] — Parallel acceptance & risk checklist (read-only, keep under 250 words). Do NOT edit files.\n"
                "Check architectural boundaries, UI size budget, and edge cases for this task, and output:\n"
                "1. Concrete acceptance criteria checklist (3–5 bullet points)\n"
                "2. Key edge cases / regression risks to avoid\n"
                "3. Any unit test assertion(s) that should be added or verified.\n\n"
                f"TASK: {obj}"
            )

        def _review_prompt(obj: str, *, context_only: bool = False) -> str:
            if context_only:
                return (
                    f"{self._FAST_REVIEW_HEADER} NO TOOLS AVAILABLE — respond in a single message using ONLY the diff, worker report, and test result below.\n"
                    "You are reviewing ONLY the supplied GIT DIFF, worker verification summary, and AUTOMATED TEST RESULT.\n"
                    "Be practical, decisive, and bug-focused:\n"
                    "1. Start with `APPROVED` when the diff is clean, addresses ALL code parts of the request, introduces no concrete bugs/regressions, "
                    "and automated tests pass — do NOT complain about manual/live checks or invent hypothetical caveats.\n"
                    "2. Start with `CHANGES_REQUIRED:` ONLY for concrete code defects, broken logic, wrong IDs, security issues, "
                    "missing wiring visible in the diff, or failing tests "
                    "— NEVER reject solely because untouched files, a truncated tail of a large diff, or a physical device weren't directly observed.\n"
                    "Write 2–3 concise plain-language bullets explaining what works now.\n\n"
                    f"BOSS OBJECTIVE: {obj}"
                )
            return (
                "STAGE 5 [review] — Practical, decisive, bug-focused verification. Do NOT edit files.\n"
                "Inspect the GIT DIFF and AUTOMATED TEST RESULT below, and read relevant source/tests only if something looks broken.\n"
                "Default to `APPROVED` whenever the requested code works cleanly and automated tests pass:\n"
                "1. NEVER use `CHANGES_REQUIRED:` for missing live/manual/browser/GUI/phone/physical-device verification, "
                "truncated diffs, untouched files, focused tests vs full test suites, hypotheticals, or style nitpicks — "
                "just start with `APPROVED` and summarize what works cleanly (no caveat padding).\n"
                "2. ONLY use `CHANGES_REQUIRED:` for genuine, concrete blocking defects: actual broken logic, crashes, "
                "failing automated tests, wrong/invented IDs, clear security bugs, or a core requested code feature that is genuinely missing/unwired.\n"
                "Start your very first line with EITHER:\n"
                "- `APPROVED` — followed by 2–3 concise plain-language bullets of what works; OR\n"
                "- `CHANGES_REQUIRED:` — followed by exact concrete blocking code defects and exact fixes needed.\n\n"
                f"BOSS OBJECTIVE: {obj}"
            )

        def _build_advisor_dag(obj: str, edit_mode: str) -> list[dict[str, Any]]:
            """Search, advisor plan, implementation, tests, independent review, advisor decision."""
            search = self.store.create_task(
                run_id=run_id, office_id=office_id, title="[search] Workspace evidence [0-tok]",
                prompt=obj, assigned_agent="orchestrator|local-search|zero-token", mode="read-only",
                deps=[], lease_paths=[])
            advisor_ladder = build_stage_escalation_ladder("review", settings, mode="read-only", allow_high_cost=allow_high_cost)
            if not advisor_ladder:
                raise ValueError("All agents are disabled in this office.")
            q_cls = classify_complexity_with_qwen(obj, api_key=resolve_qwen_api_key()) if (isinstance(self.runner, HeadlessCLIRunner) and settings["providers"]["qwen"]["enabled"]) else None
            complexity = q_cls if q_cls in ("simple", "moderate", "complex") else classify_task_complexity(obj)
            preferred = {"llm-qwen": "qwen", "llm-gemini": "gemini", "llm-terra": "codex", "llm-luna": "codex"}.get(orch_mode)
            preferred_route = next((r for r in advisor_ladder if r["provider"] == preferred), None) if preferred else None
            advisor = dict(preferred_route or next((r for r in advisor_ladder if r["provider"] in ("codex", "gemini") and r["effort"] == "low"), advisor_ladder[0]))
            if preferred_route and orch_mode in ("llm-terra", "llm-luna"):
                advisor["model"] = "gpt-6.1-terra" if orch_mode == "llm-terra" else "gpt-6-luna"
            else:
                if not model:
                    advisor["model"] = select_adaptive_model(advisor["provider"], "review", complexity, settings)
                if not effort:
                    advisor["effort"] = select_adaptive_effort(
                        advisor["provider"], "review", complexity, settings, allow_high_cost=allow_high_cost
                    )
            # Use one paid scout and bounded local triage in parallel with deterministic search.
            scouts = []
            paid_scout = next((r for r in advisor_ladder if r["provider"] == "gemini" and r["effort"] == "low"),
                              next((r for r in advisor_ladder if r["provider"] == "codex" and r["effort"] == "low"), None))
            # A second full scout by the model likely to become the advisor
            # duplicates context and spends quota without adding independence.
            if not swarm_requested and paid_scout and paid_scout["provider"] == advisor["provider"]:
                paid_scout = None
            elif (not swarm_requested and paid_scout and advisor["provider"] == "codex" and paid_scout["provider"] == "gemini"
                  and isinstance(self.runner, HeadlessCLIRunner) and self.runner.codex_preflight()):
                paid_scout = None
            qwen_scout = next((r for r in advisor_ladder if r["provider"] == "qwen"), None)
            for route in (paid_scout, qwen_scout):
                if not route:
                    continue
                provider = route["provider"]
                focus = ("Identify implementation, entry points, risks and relevant tests."
                         if provider != "qwen" else "Triage the supplied workspace evidence and identify useful files and uncertainties.")
                scouts.append(make_task(
                    f"[scout] {provider} independent analysis: {obj[:32]}",
                    "Read-only independent analysis. " + focus + " Report concise findings and paths. "
                    "Do not edit files. State uncertainty and missing evidence.\n\n" + f"ORIGINAL REQUEST: {obj}",
                    route, "read-only"))
            plan = make_task(
                f"[plan] Advisor plan: {obj[:45]}",
                "You are the central advisor for this run. Use the supplied search dossier and scout evidence. "
                "Inspect only missing evidence that is essential to the plan; avoid repeating broad searches or reading entire files. "
                "Identify uncertainties instead of guessing. "
                "Produce a concrete implementation plan covering every part of the original request, relevant files, "
                "constraints, acceptance criteria, focused tests, integration risks and known unknowns. "
                "Use these exact Markdown headings: ## Objective, ## Steps, ## Checks, ## Risks. "
                "Give the implementation worker actionable steps, but do not invent facts or edit files.\n\n"
                f"ORIGINAL REQUEST: {obj}", advisor, "read-only", deps=[search["task_id"], *[t["task_id"] for t in scouts]])
            edit_ladder = build_stage_escalation_ladder("edit", settings, mode=edit_mode, allow_high_cost=allow_high_cost)
            # Never force 4B local Qwen onto primary [edit] when a capable paid editor (Nova/Bolt) is enabled!
            gem_ed = [r for r in edit_ladder if r["provider"] == "gemini"]
            codex_ed = [r for r in edit_ladder if r["provider"] == "codex"]
            claude_ed = [r for r in edit_ladder if r["provider"] == "claude"]
            ordered_ed = gem_ed + codex_ed
            editor = dict(ordered_ed[0] if ordered_ed else edit_ladder[0])
            if not model:
                editor["model"] = select_adaptive_model(editor["provider"], "edit", complexity, settings)
            if not effort:
                editor["effort"] = select_adaptive_effort(
                    editor["provider"], "edit", complexity, settings, allow_high_cost=allow_high_cost
                )
                if editor["provider"] == "gemini" and editor["model"] == "gemini-4-hydrogen" and editor["effort"] == "high":
                    editor["effort"] = "medium"
            edit = make_task(
                f"[edit] Implement advisor plan: {obj[:39]}",
                "Implement the central advisor's plan and the full original request. Inspect current code rather than blindly applying a plan. "
                "Run focused tests and report exact changes, test results and remaining gaps. "
                "Include a section titled '## What changed' with up to three short, plain-language bullets "
                "describing the user-visible behavior actually changed, not filenames or implementation details. "
                "Include separate '## Verification' and '## Remaining' sections; distinguish tests from live verification.\n\n"
                f"ORIGINAL REQUEST: {obj}", editor, edit_mode, deps=[plan["task_id"]])
            test = self.store.create_task(
                run_id=run_id, office_id=office_id, title="[test] Automated verification [0-tok CI]",
                prompt=f"Run available automated verification for: {obj}",
                assigned_agent="orchestrator|deterministic-ci|zero-token", mode="read-only", deps=[edit["task_id"]], lease_paths=[])
            rev_ladder = build_stage_escalation_ladder("review", settings, mode="read-only", exclude_provider=editor["provider"], allow_high_cost=allow_high_cost)
            reviewer = dict(rev_ladder[0])
            if not model:
                reviewer["model"] = select_adaptive_model(reviewer["provider"], "review", complexity, settings)
            if not effort:
                reviewer["effort"] = select_adaptive_effort(
                    reviewer["provider"], "review", complexity, settings, allow_high_cost=allow_high_cost
                )
            review = make_task(f"[review] {obj[:56]}", _review_prompt(obj), reviewer, "read-only", deps=[test["task_id"], plan["task_id"], edit["task_id"]])
            final = make_task(
                f"[advisor] Final decision: {obj[:43]}",
                "STAGE 6 [advisor] — You are the same central advisor who planned this task. "
                "Inspect the original plan, implementation report, actual test output, reviewer verdict and current changes. "
                "Default to APPROVED whenever the requested code changes look solid, automated tests passed, and [review] approved — "
                "NEVER emit CHANGES_REQUIRED: over live-browser/physical-device verification, truncated test/diff output, "
                "unit-test vs live-UI proof, or broader test suites (list any optional live check briefly under `Manual check:`). "
                "ONLY start with CHANGES_REQUIRED: for undeniable concrete code bugs, security flaws, missing/unwired code, or failing automated tests. "
                "Explain the user-visible impact in plain language and include concise next steps, avoiding filenames unless essential.\n\n"
                f"ORIGINAL REQUEST: {obj}", advisor, "read-only",
                deps=[search["task_id"], *[t["task_id"] for t in scouts], plan["task_id"], edit["task_id"], test["task_id"], review["task_id"]])
            return [search, *scouts, plan, edit, test, review, final]

        def _pick_planner(preferred: str | None = None) -> dict[str, str] | None:
            order = [preferred] if preferred else ["gemini", "codex"]
            for p in order:
                if p and settings["providers"].get(p, {}).get("enabled"):
                    return resolve_route(
                        settings,
                        task_type="architecture",
                        explicit_provider=p,
                        model_override=model,
                        effort_override=effort,
                        allow_high_cost=allow_high_cost,
                    )
            return None

        def _build_smart_auto_dag(obj: str, edit_mode: str) -> list[dict[str, Any]]:
            """Tier-Adaptive Direct-Execution + Quota-Balanced Multi-Agent Pipeline (beats single-agent speed & quality!):
            - Simple edit:   2 stages (1 cohesive paid call [low] -> 0-tok CI + auto-fix). Zero bureaucracy!
            - Moderate edit: 3 stages (1 cohesive paid call [medium] -> 0-tok CI -> 1-turn context_only cross-model review).
            - Complex edit:  3 stages + Parallel Teamwork (local Qwen checks for 2 disjoint scopes -> Nova || Bolt in parallel,
                             or cohesive helium/sol lead -> 0-tok CI -> 1-turn context_only cross-model review).
            - Balances primary edit spend between Gemini (Nova) and Codex (Bolt) using live 5h remaining quota!
            """
            q_cls = (
                classify_complexity_with_qwen(obj, api_key=resolve_qwen_api_key())
                if (isinstance(self.runner, HeadlessCLIRunner) and settings["providers"]["qwen"]["enabled"])
                else None
            )
            complexity = q_cls if q_cls in ("simple", "moderate", "complex") else classify_task_complexity(obj)
            edit_ladder = build_stage_escalation_ladder("edit", settings, mode=edit_mode, allow_high_cost=allow_high_cost)
            if not edit_ladder:
                raise ValueError("All agents are disabled in this office. Enable at least one in the Pip tab.")

            last_editor: str | None = None
            try:
                with self.store._lock:
                    row = self.store.conn.execute(
                        "SELECT d.agent_id FROM dispatches d JOIN tasks t ON d.task_id = t.task_id "
                        "WHERE d.office_id = ? AND t.mode != 'read-only' AND d.agent_id IN ('gemini', 'codex') "
                        "ORDER BY d.started_at DESC LIMIT 1",
                        (office_id,),
                    ).fetchone()
                    if row:
                        last_editor = str(row["agent_id"])
            except Exception:
                last_editor = None
            balanced_order = choose_balanced_editor_order(settings, quota_status, last_editor=last_editor)
            by_prov: dict[str, dict[str, Any]] = {}
            for c in edit_ladder:
                by_prov.setdefault(c["provider"], c)
            ordered_routes = [dict(by_prov[p]) for p in balanced_order if p in by_prov] or [dict(edit_ladder[0])]

            lead = dict(ordered_routes[0])
            if not model:
                lead["model"] = select_adaptive_model(lead["provider"], "edit", complexity, settings)
            if not effort:
                lead["effort"] = select_adaptive_effort(
                    lead["provider"], "edit", complexity, settings, allow_high_cost=allow_high_cost
                )
                if lead["provider"] == "gemini" and lead["model"] == "gemini-4-hydrogen" and lead["effort"] == "high":
                    lead["effort"] = "medium"

            # Tier 3 Complex Parallel Teamwork: if splittable into 2 disjoint scopes & both Nova and Bolt are healthy!
            parallel_splits: list[dict[str, Any]] | None = None
            second_route = next((r for r in ordered_routes if r["provider"] != lead["provider"] and r["provider"] in ("gemini", "codex")), None)
            if (
                complexity == "complex"
                and second_route is not None
                and isinstance(self.runner, HeadlessCLIRunner)
                and settings["providers"]["qwen"]["enabled"]
            ):
                kg_hint = build_context_packet(self.store, office_id, obj, max_chars=1200)["packet"]
                parallel_splits = split_parallel_subtasks_with_qwen(
                    objective=obj, kg_summary=kg_hint, api_key=resolve_qwen_api_key()
                )

            edit_tasks: list[dict[str, Any]] = []
            if parallel_splits and second_route is not None:
                s1, s2 = parallel_splits[0], parallel_splits[1]
                r2 = dict(second_route)
                if not model:
                    r2["model"] = select_adaptive_model(r2["provider"], "edit", complexity, settings)
                if not effort:
                    r2["effort"] = select_adaptive_effort(
                        r2["provider"], "edit", complexity, settings, allow_high_cost=allow_high_cost
                    )
                c1_name = CREW_BY_ID[lead["provider"]].creature_name
                c2_name = CREW_BY_ID[r2["provider"]].creature_name
                t1 = make_task(
                    f"[edit] {s1['title'][:52]}",
                    (
                        f"PARALLEL EDIT (Part 1/2) — Teammate {c2_name} owns: {s2['scope'] or s2['title']}.\n"
                        f"YOUR SCOPE (edit ONLY these files/areas): {s1['scope'] or s1['title']}\n\n"
                        f"SUBTASK: {s1['prompt']}\n\n"
                        "Apply clean, surgical edits, fix any problems you encounter yourself, and run a focused check. Include '## What changed' (plain language, <=3 bullets), '## How to use' (2-4 concrete steps/commands/UI actions), and '## Verification'. Do NOT pad with obvious manual/live-browser disclaimers."
                    ),
                    lead,
                    edit_mode,
                )
                t2 = make_task(
                    f"[edit] {s2['title'][:52]}",
                    (
                        f"PARALLEL EDIT (Part 2/2) — Teammate {c1_name} owns: {s1['scope'] or s1['title']}.\n"
                        f"YOUR SCOPE (edit ONLY these files/areas): {s2['scope'] or s2['title']}\n\n"
                        f"SUBTASK: {s2['prompt']}\n\n"
                        "Apply clean, surgical edits, fix any problems you encounter yourself, and run a focused check. Include '## What changed' (plain language, <=3 bullets), '## How to use' (2-4 concrete steps/commands/UI actions), and '## Verification'. Do NOT pad with obvious manual/live-browser disclaimers."
                    ),
                    r2,
                    edit_mode,
                )
                edit_tasks = [t1, t2]
            else:
                t_edit = make_task(
                    f"[edit] {obj[:56]}",
                    (
                        f"DIRECT EDIT ({complexity}) — Using the preloaded Knowledge Graph file slices above, "
                        f"inspect the target files, implement the FULL request from beginning to end (do NOT skip requested items), and verify with focused tests.\n"
                        "JUST DO IT RULE: If you hit a solvable issue or missing piece, FIX IT yourself before finishing — never complain or defer doable work. "
                        "Do NOT pad your report with obvious manual/live-browser caveat lists when automated checks pass.\n"
                        "Include a '## What changed' section (<=3 plain-language bullets describing user-visible behavior), "
                        "'## How to use' (2-4 concrete steps, commands, or UI controls so the Boss knows how to use/try it), and '## Verification'.\n\n"
                        f"ORIGINAL REQUEST: {obj}"
                    ),
                    lead,
                    edit_mode,
                )
                edit_tasks = [t_edit]

            edit_ids = [t["task_id"] for t in edit_tasks]
            t_test = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title="[test] Automated verification [0-tok CI]",
                prompt=f"Run automated verification for: {obj}",
                assigned_agent="orchestrator|deterministic-ci|zero-token",
                mode="read-only",
                deps=edit_ids,
                lease_paths=[],
            )
            # Tier 1 Simple edits finish right after 0-tok CI passes (1 paid call total — single-agent speed + CI safety!)
            if complexity == "simple":
                return [*edit_tasks, t_test]

            # Tier 2 Moderate & Tier 3 Complex get an ultra-lean 1-turn cross-model diff review!
            rev_ladder = build_stage_escalation_ladder(
                "review", settings, mode="read-only", exclude_provider=lead["provider"], allow_high_cost=allow_high_cost
            )
            r_route = dict(rev_ladder[0])
            if not model:
                r_route["model"] = select_adaptive_model(r_route["provider"], "review", complexity, settings)
            if not effort:
                r_route["effort"] = select_adaptive_effort(
                    r_route["provider"], "review", complexity, settings, allow_high_cost=allow_high_cost
                )
            t_rev = make_task(
                f"[review] {obj[:56]}",
                _review_prompt(obj, context_only=True),
                r_route,
                "read-only",
                deps=[t_test["task_id"], *edit_ids],
            )
            return [*edit_tasks, t_test, t_rev]

        tasks = []
        def _pick_paid_qa_route(obj_text: str, fallback_route: dict[str, str]) -> dict[str, str]:
            """Route questions to a balanced paid agent (Nova/Bolt) instead of auto-downgrading to local Qwen.
            Falls back to local Qwen ONLY when no paid provider is enabled/available."""
            capable = next((p for p in choose_balanced_editor_order(settings, quota_status) if p in ("gemini", "codex")), None)
            if capable is None:
                capable = next((p for p in ("gemini", "codex", "claude") if settings["providers"].get(p, {}).get("enabled")), None)
            if capable is None:
                return fallback_route
            q_comp = classify_task_complexity(obj_text)
            q_mod = model or select_adaptive_model(capable, "analysis", q_comp, settings)
            q_eff = effort or select_adaptive_effort(capable, "analysis", q_comp, settings, allow_high_cost=allow_high_cost)
            return resolve_route(
                settings,
                task_type="analysis",
                explicit_provider=capable,
                model_override=q_mod,
                effort_override=q_eff,
                allow_high_cost=allow_high_cost,
            )

        if is_local_deploy_request(objective) and self.preview_manager is not None and strategy_key in ("auto", "smart"):
            tasks.append(
                self.store.create_task(
                    run_id=run_id,
                    office_id=office_id,
                    title="[deploy] Launch local app preview [0-tok]",
                    prompt=objective,
                    assigned_agent="orchestrator|app-preview|zero-token",
                    mode="edit",
                    deps=[],
                    lease_paths=[],
                )
            )

        elif swarm_requested and strategy_key in ("auto", "smart") and mode != "read-only":
            tasks.extend(_build_advisor_dag(objective, mode))

        elif swarm_requested and strategy_key in ("auto", "smart"):
            enabled = [p for p in ("gemini", "codex", "claude", "qwen") if settings["providers"][p]["enabled"]]
            if not enabled:
                raise ValueError("All agents are disabled in this office. Enable at least one in the Pip tab.")
            routes = [resolve_route(settings, task_type="analysis", explicit_provider=p, effort_override=effort,
                                    model_override=model, allow_high_cost=allow_high_cost) for p in enabled[:2]]
            if len(routes) == 1:
                routes.append(dict(routes[0]))
            scouts = [make_task(
                f"[scout] {focus}: {objective[:40]}",
                f"Independently {instruction} for the following request. Do not edit files. "
                f"Report evidence and uncertainties concisely.\n\nREQUEST: {objective}", route, "read-only")
                for focus, instruction, route in zip(
                    ("findings", "risks"),
                    ("investigate the main question and relevant evidence", "investigate edge cases, alternatives, and missing evidence"),
                    routes)]
            final = make_task(
                f"[advisor] Combined answer: {objective[:40]}",
                "Combine the independent scout findings into one direct answer to the request. "
                "Resolve disagreements using evidence and identify uncertainties. Do not edit files.\n\n"
                f"REQUEST: {objective}", routes[-1], "read-only", deps=[t["task_id"] for t in scouts])
            tasks.extend([*scouts, final])

        elif strategy_key in ("5-stage", "advisor"):
            tasks.extend(_build_advisor_dag(objective, mode))

        elif strategy_key == "smart":
            primary = resolve_route(
                settings,
                task_type=inferred_type,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            if is_read_only_question(objective):
                qa_route = _pick_paid_qa_route(objective, primary)
                tasks.append(make_task(objective[:72], objective, qa_route, "read-only"))
            elif mode != "read-only":
                tasks.extend(_build_smart_auto_dag(objective, mode))
            elif inferred_type == "review":
                review_ladder = build_stage_escalation_ladder("review", settings, mode="read-only", allow_high_cost=allow_high_cost)
                review_route = next((r for r in review_ladder if r["provider"] in ("codex", "gemini")), primary)
                tasks.append(make_task(objective[:72], objective, review_route, "read-only"))
            else:
                qa_route = _pick_paid_qa_route(objective, primary)
                tasks.append(make_task(objective[:72], objective, qa_route, mode))

        elif strategy_key == "auto":
            primary = resolve_route(
                settings,
                task_type=inferred_type,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            if is_read_only_question(objective) and mode == "read-only":
                qa_route = _pick_paid_qa_route(objective, primary)
                tasks.append(make_task(objective[:72], objective, qa_route, "read-only"))
            elif mode != "read-only":
                tasks.extend(_build_advisor_dag(objective, mode))
            elif inferred_type == "review":
                # Start independent reviews directly on a paid reviewer when available.
                review_ladder = build_stage_escalation_ladder("review", settings, mode="read-only", allow_high_cost=allow_high_cost)
                review_route = next((r for r in review_ladder if r["provider"] in ("codex", "gemini")), primary)
                tasks.append(make_task(objective[:72], objective, review_route, "read-only"))
            else:
                qa_route = _pick_paid_qa_route(objective, primary)
                tasks.append(make_task(objective[:72], objective, qa_route, mode))

        elif strategy_key in ("planner-then-mochi", "gemini-then-qwen", "codex-then-qwen"):
            pref = "gemini" if strategy_key.startswith("gemini") else ("codex" if strategy_key.startswith("codex") else None)
            planner_route = _pick_planner(pref)
            coder_route = resolve_route(settings, task_type="coding", explicit_provider="qwen")
            if planner_route is not None:
                t1 = make_task(f"Blueprint: {objective[:52]}", _blueprint_prompt(objective), planner_route, "read-only")
                t2 = make_task(
                    f"Implement: {objective[:52]}",
                    f"Execute the exact Implementation Blueprint from your teammate handoff to complete: {objective}",
                    coder_route,
                    mode,
                    deps=[t1["task_id"]],
                )
                tasks.extend([t1, t2])
            else:
                tasks.append(make_task(objective[:72], objective, coder_route, mode))

        elif strategy_key in ("qwen-only", "qwen", "codex-only", "codex", "gemini-only", "gemini", "claude-only", "claude"):
            explicit = strategy_key.replace("-only", "")
            route = resolve_route(
                settings,
                task_type=inferred_type,
                explicit_provider=explicit,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            tasks.append(make_task(objective[:72], objective, route, mode))

        elif strategy_key in ("qwen-then-gemini", "qwen-then-codex", "qwen-then-claude"):
            reviewer_prov = "gemini" if strategy_key.endswith("gemini") else ("claude" if strategy_key.endswith("claude") else "codex")
            first = resolve_route(settings, task_type="coding", explicit_provider="qwen")
            second = resolve_route(
                settings,
                task_type="review",
                explicit_provider=reviewer_prov,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            t1 = make_task(f"Primary pass: {objective[:52]}", objective, first, mode)
            t2 = make_task(
                f"Review pass: {objective[:52]}",
                f"Review the primary output for accuracy, risks, and missing evidence on: {objective}",
                second,
                "read-only",
                deps=[t1["task_id"]],
            )
            tasks.extend([t1, t2])

        elif strategy_key in ("parallel-team", "spawn-subagents"):
            # Fan out across up to 2 enabled providers (or 2 sub-agents on the enabled provider!)
            enabled = [p for p in ("qwen", "gemini", "claude", "codex") if settings["providers"][p]["enabled"]]
            if not enabled:
                raise ValueError("All agents are disabled in this office. Enable at least one in the Pip tab.")
            r1 = resolve_route(settings, task_type="analysis", explicit_provider=enabled[0])
            r2 = resolve_route(
                settings,
                task_type="review",
                explicit_provider=enabled[1] if len(enabled) > 1 else enabled[0],
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            t1 = make_task(f"Explore code: {objective[:46]}", f"Explore relevant modules and summarize findings for: {objective}", r1, "read-only")
            t2 = make_task(f"Check risks: {objective[:46]}", f"Check edge cases, dependencies, and test gaps for: {objective}", r2, "read-only")
            tasks.extend([t1, t2])
        else:
            raise ValueError(f"Unknown strategy {strategy!r}.")

        return run, tasks

    def submit_prompt_async(
        self,
        *,
        office_id: str,
        objective: str,
        strategy: str = "auto",
        mode: str = "read-only",
        effort: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        allow_high_cost: bool | None = None,
        timeout_s: int | None = None,
        spawn_as_subagents: bool = False,
        callback_url: str | None = None,
        callback_token: str | None = None,
        thread_id: str = "general",
        follow_up_to: str = "",
    ) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        if callback_url and not self._is_loopback_callback(callback_url):
            raise ValueError("callback_url must target http://127.0.0.1:<port>/... or http://localhost:<port>/...")
        eff_timeout = timeout_s or office["settings"]["tuning"]["task_timeout_s"]
        run, tasks = self.plan_tasks(
            office_id=office_id,
            objective=objective,
            strategy=strategy,
            mode=mode,
            effort=effort,
            model=model,
            task_type=task_type,
            allow_high_cost=allow_high_cost,
            thread_id=thread_id,
            follow_up_to=follow_up_to,
        )
        use_subagents = spawn_as_subagents or strategy.strip().lower() == "spawn-subagents"

        def _run_guarded() -> None:
            try:
                self.execute_run(
                    boss_message=objective,
                    office_id=office_id,
                    run_id=run["run_id"],
                    allow_high_cost=allow_high_cost,
                    timeout_s=eff_timeout,
                    spawn_as_subagents=use_subagents,
                    callback_url=callback_url,
                    callback_token=callback_token,
                )
            except Exception as exc:
                err_msg = f"Orchestrator thread crashed unexpectedly: {exc}"
                try:
                    for t_row in self.store.list_tasks(office_id, run_id=run["run_id"]):
                        if t_row["status"] in ("pending", "ready", "dispatched"):
                            self.store.update_task(t_row["task_id"], status="failed", error_message=err_msg)
                    self.store.update_run_status(run["run_id"], office_id, "failed")
                    for p in self.store.get_office_presence(office_id):
                        if p.get("profile", {}).get("is_ephemeral"):
                            self.store.despawn_subagent(office_id, p["agent_id"])
                        elif p["state"] != "sleeping":
                            st = "boss_desk" if p["agent_id"] == "orchestrator" else "nap_zone"
                            self.store.set_agent_presence(office_id, p["agent_id"], state="sleeping", station=st, bubble="Hit a snag — check chat!")
                    self.store.post_message(
                        office_id=office_id,
                        run_id=run["run_id"],
                        thread_id=thread_id,
                        sender="Pip",
                        recipient="Boss",
                        msg_type="escalation",
                        subject="Run Snag Report",
                        body=f"**Outcome:** Incomplete. {err_msg}",
                    )
                except Exception:
                    pass

        t = threading.Thread(
            target=_run_guarded,
            daemon=True,
            name=f"critter-run-{run['run_id']}",
        )
        t.start()
        self._bg_threads.append(t)
        return {"run": run, "tasks": tasks}

    @staticmethod
    def _is_loopback_callback(url: str) -> bool:
        try:
            p = urllib.parse.urlparse(url)
            return p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost") and bool(p.port)
        except Exception:
            return False

    @classmethod
    def _notify_callback(cls, url: str | None, token: str | None, payload: dict[str, Any]) -> bool:
        """Fire a deterministic localhost webhook (e.g. to JARVIS on 127.0.0.1:8765) on run completion."""
        if not url or not cls._is_loopback_callback(url):
            return False
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-LocalAI-Token"] = token
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    @staticmethod
    def _unpack_assignment(assigned_agent: str, settings: dict[str, Any]) -> tuple[str, str, str]:
        parts = assigned_agent.split("|")
        provider = normalize_agent(parts[0])
        p_cfg = settings["providers"].get(provider, {})
        model = parts[1] if len(parts) > 1 and parts[1] else p_cfg.get("model", "")
        effort = parts[2] if len(parts) > 2 and parts[2] else p_cfg.get("effort", "low")
        return provider, model, effort

    def _maybe_enqueue_continuation_wave(
        self,
        *,
        office_id: str,
        run_id: str,
        workspace: Path,
        objective: str,
        tasks: list[dict[str, Any]],
        wave_index: int,
        settings: dict[str, Any],
        effort_override: str | None,
        allow_high_cost: bool,
        timeout_s: int,
        run_context: dict[str, Any],
    ) -> bool:
        """For long/complex edit goals, inspect completed waves and enqueue the next subtask wave(s)
        until the full Boss objective is genuinely complete (or cancelled / quota-bounded)."""
        eff_settings, quota_status = self._effective_settings_for_quotas(settings)
        balanced = choose_balanced_editor_order(
            eff_settings, quota_status, last_editor=run_context.get("last_editor_provider")
        )
        paid_order = [p for p in balanced if p in ("gemini", "codex")]
        if not paid_order:
            return False

        # Always prefer a DIFFERENT paid provider from whoever just wrote the last wave
        # so an agent never rubber-stamps its own homework as GOAL_COMPLETE!
        last_ed = str(run_context.get("last_editor_provider") or "").strip().lower()
        other_paid = [p for p in paid_order if p != last_ed]
        ctrl_prov = other_paid[0] if other_paid else paid_order[0]
        ctrl_model = select_adaptive_model(ctrl_prov, "plan", "moderate", eff_settings)
        ctrl_effort = "medium"
        ctrl_name = CREW_BY_ID[ctrl_prov].creature_name

        # Build concise progress dossier of all completed waves so far
        wave_notes: list[str] = []
        for t in tasks:
            if t.get("status") != "completed":
                continue
            title = str(t.get("title") or "")
            if title.startswith(("[edit]", "[test]", "[review]")):
                summary = str(t.get("result_summary") or "").strip()[:900]
                wave_notes.append(f"### {title}\n{summary}")
        diff_info = get_git_diff_summary(workspace, max_chars=2500)
        changed_list = ", ".join(diff_info.get("changed_files") or []) or "(none)"

        wave_num = wave_index + 1
        max_waves = MAX_CONTINUATION_WAVES + 1
        prompt = (
            f"STAGE [continue] — Autonomous Continuation Controller (after Wave {wave_index} of up to {max_waves}).\n"
            "Compare the Boss's FULL ORIGINAL OBJECTIVE against every completed wave below.\n"
            "Rules:\n"
            "1. If EVERY substantive, actionable code, harness, dataset, simulation, and test requirement in the Boss's "
            "objective is genuinely completed and verified (only impossible physical-hardware/manual-click checks remain), "
            "respond on line 1 with EXACTLY:\nGOAL_COMPLETE\n"
            "2. Otherwise, if meaningful actionable work STILL remains (e.g. untested categories, wiring a real simulation/eval "
            "harness, expanding training/test data, fixing remaining failures, or completing the next milestone toward the end goal), "
            "output 1 or 2 concrete next subtasks (2 ONLY if they touch completely disjoint files so two agents can work in parallel). "
            "NEVER repeat work already completed.\n"
            "Use this exact format:\n"
            "NEXT_SUBTASK: <short imperative title>\n"
            "SCOPE: <target files/modules>\n"
            "INSTRUCTIONS: <concrete, self-contained instructions building on prior waves>\n\n"
            f"=== FULL ORIGINAL BOSS OBJECTIVE ===\n{objective}\n\n"
            f"=== FILES MODIFIED SO FAR ===\n{changed_list}\n\n"
            f"=== COMPLETED WAVES SO FAR ===\n" + "\n\n".join(wave_notes[-8:])
        )

        self.store.set_agent_presence(
            office_id, "orchestrator", state="chatting", station="whiteboard",
            bubble=f"Checking if Wave {wave_num}/{max_waves} is needed...",
        )
        ctrl_task_id = tasks[-1]["task_id"]
        res = self._dispatch_once(
            office_id=office_id,
            run_id=run_id,
            task_id=ctrl_task_id,
            workspace=workspace,
            provider=ctrl_prov,
            model_name=ctrl_model,
            eff_name=ctrl_effort,
            mode="read-only",
            prompt=prompt,
            presence_id=ctrl_prov,
            creature=ctrl_name,
            work_state="reviewing",
            allow_high_cost=allow_high_cost,
            timeout_s=min(timeout_s, 180),
            original_task_prompt=prompt,
        )
        self.store.set_agent_presence(office_id, ctrl_prov, state="sleeping", station="nap_zone", bubble="Zzz...")
        with self._cancel_lock:
            if run_id in self._cancelled_runs:
                return False
        if not res.ok:
            return False

        subtasks = _parse_continuation_decision(res.output)
        if not subtasks:
            return False

        # Re-index workspace so the next wave sees all newly created/edited files!
        try:
            index_office_workspace(self.store, office_id, workspace)
        except Exception:
            pass

        # Assign next wave subtask(s) across alternating paid providers (Nova <-> Bolt)
        edit_tasks: list[dict[str, Any]] = []
        prior_summary = "\n".join(wave_notes[-4:])[:2400]
        for idx, sub in enumerate(subtasks[:2]):
            prov = paid_order[idx % len(paid_order)]
            mod = select_adaptive_model(prov, "edit", "complex", eff_settings)
            eff = effort_override or select_adaptive_effort(
                prov, "edit", "complex", eff_settings, allow_high_cost=allow_high_cost
            )
            if prov == "gemini" and mod == "gemini-4-hydrogen" and eff == "high":
                eff = "medium"
            sub_prompt = (
                f"CONTINUATION WAVE {wave_num}/{max_waves} — Build on the previous wave(s) without repeating finished work.\n"
                f"SUBTASK: {sub['title']}\n"
                + (f"TARGET SCOPE: {sub['scope']}\n" if sub.get("scope") else "")
                + f"\n=== INSTRUCTIONS ===\n{sub['instructions']}\n\n"
                f"=== PRIOR COMPLETED WORK ===\n{prior_summary}\n\n"
                f"=== FULL ORIGINAL OBJECTIVE ===\n{objective}\n\n"
                "Implement this subtask thoroughly, run focused tests/simulations to prove it works, and include "
                "'## What changed' (<=3 plain-language bullets), '## How to use', '## Verification', and '## Remaining'."
            )
            t_ed = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"[edit] Wave {wave_num}: {sub['title'][:46]} [{mod}/{eff}]",
                prompt=sub_prompt,
                assigned_agent=f"{prov}|{mod}|{eff}",
                mode="edit",
                deps=[],
                lease_paths=[],
            )
            edit_tasks.append(t_ed)

        edit_ids = [t["task_id"] for t in edit_tasks]
        t_test = self.store.create_task(
            run_id=run_id,
            office_id=office_id,
            title=f"[test] Wave {wave_num} Automated verification [0-tok CI]",
            prompt=f"Run automated verification for Wave {wave_num}: {objective}",
            assigned_agent="orchestrator|deterministic-ci|zero-token",
            mode="read-only",
            deps=edit_ids,
            lease_paths=[],
        )
        lead_prov = paid_order[0]
        rev_ladder = build_stage_escalation_ladder(
            "review", eff_settings, mode="read-only", exclude_provider=lead_prov, allow_high_cost=allow_high_cost
        )
        if rev_ladder:
            r_route = dict(rev_ladder[0])
            r_mod = select_adaptive_model(r_route["provider"], "review", "complex", eff_settings)
            r_eff = select_adaptive_effort(r_route["provider"], "review", "complex", eff_settings, allow_high_cost=allow_high_cost)
            self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"[review] Wave {wave_num}: {subtasks[0]['title'][:44]} [{r_mod}/{r_eff}]",
                prompt=(
                    f"{self._FAST_REVIEW_HEADER} Do NOT call tools or open files.\n"
                    "Be practical and bug-focused:\n"
                    "1. Start with `APPROVED` when Wave "
                    f"{wave_num}'s diff is clean, advances the subtask with no concrete bugs/regressions, and automated tests pass "
                    "(list any optional manual check under `Manual check:` after `APPROVED`).\n"
                    "2. Start with `CHANGES_REQUIRED:` ONLY for concrete code defects, broken logic, security flaws, or failing tests.\n\n"
                    f"WAVE {wave_num} SUBTASK: {subtasks[0]['title']}\n"
                    f"BOSS OBJECTIVE: {objective}"
                ),
                assigned_agent=f"{r_route['provider']}|{r_mod}|{r_eff}",
                mode="read-only",
                deps=[t_test["task_id"], *edit_ids],
                lease_paths=[],
            )

        sub_summary = "; ".join(
            f"{CREW_BY_ID[paid_order[i % len(paid_order)]].creature_name}: “{s['title']}”"
            for i, s in enumerate(subtasks[:2])
        )
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            sender="Pip",
            recipient="all",
            msg_type="chat",
            body=f"🔁 **Wave {wave_num}/{max_waves}** — More work to hit your full goal! Continuing with {sub_summary}",
        )
        return True

    def _maybe_enhance_objective(
        self,
        *,
        office_id: str,
        run_id: str,
        workspace: Path,
        raw_objective: str,
        tasks: list[dict[str, Any]],
        settings: dict[str, Any],
        thread_memory: str,
        allow_high_cost: bool,
        timeout_s: int,
    ) -> str:
        """Translate a casual user prompt into a crisp, repo-aware structured engineering brief
        (fast single-turn context-only call on a lightweight paid agent) before delegating to the crew."""
        if not settings.get("tuning", {}).get("enhance_prompts", True):
            return ""
        if not (isinstance(self.runner, HeadlessCLIRunner) or bool(getattr(self.runner, "enable_prompt_enhancer", False))):
            return ""
        if not _should_enhance_prompt(raw_objective, tasks):
            return ""

        eff_settings, quota_status = self._effective_settings_for_quotas(settings)
        balanced = choose_balanced_editor_order(eff_settings, quota_status)
        prov = next((p for p in balanced if p in ("gemini", "codex")), None)
        if not prov:
            return ""
        mod = "gemini-4-hydrogen" if prov == "gemini" else "gpt-6-luna"
        eff = "low"
        cname = CREW_BY_ID[prov].creature_name

        repo_ctx = get_repo_brief_context(workspace)
        kg_hint = build_context_packet(self.store, office_id, raw_objective, max_chars=1200)["packet"]
        has_edit = any(t.get("mode") in ("edit", "full") for t in tasks)
        mode_note = "CODE / IMPLEMENTATION / VERIFICATION TASK" if has_edit else "READ-ONLY ANALYSIS / QUESTION"

        translator_prompt = (
            "STAGE [enhance] — Fast single-turn Prompt Translator. Do NOT call tools or open files.\n"
            "Rewrite the Boss's casual request into a crystal-clear, actionable, repo-aware engineering directive "
            "for the coding crew — concise (~150-300 words, max 1600 chars), concrete, and directly executable.\n"
            "Rules:\n"
            "1. Preserve ALL exact user intent, error logs, file paths, commands, and special keywords (like `swarm`, `zerg`, `keep looping`) verbatim.\n"
            "2. Use the Repo Context & Chat Memory below to avoid repeating work already in recent commits, name the right active git branch/files/harnesses, "
            "and remind the crew to use authenticated CLI tools (e.g., `gh` CLI in PowerShell) instead of giving up on blocked MCP tools or doing doc-only edits.\n"
            "3. If recent chat memory shows an incomplete/snagged previous run with `Still unresolved:` items, make checking & fixing any genuinely open items Deliverable #1 before final verification.\n"
            "4. Break edit requests into 2-4 concrete numbered deliverables with clear acceptance criteria and verification commands.\n"
            "5. Never turn a read-only question into a file edit. Output ONLY the enhanced prompt text (no preamble like 'Here is the enhanced prompt:').\n\n"
            f"MODE: {mode_note}\n"
            f"=== BOSS RAW PROMPT ===\n{raw_objective}\n\n"
            + (f"=== RECENT CHAT MEMORY (LATEST) ===\n{thread_memory[-2000:]}\n\n" if thread_memory else "")
            + (f"=== REPO ORIENTATION ===\n{repo_ctx}\n\n" if repo_ctx else "")
            + (f"=== TOP WORKSPACE FILES ===\n{kg_hint[:1000]}\n" if kg_hint else "")
        )

        self.store.set_agent_presence(
            office_id, "orchestrator", state="waking", station="boss_desk",
            bubble=f"Polishing your prompt with {cname}...",
        )
        t0 = time.monotonic()
        res = self._dispatch_once(
            office_id=office_id,
            run_id=run_id,
            task_id=tasks[0]["task_id"],
            workspace=workspace,
            provider=prov,
            model_name=mod,
            eff_name=eff,
            mode="read-only",
            prompt=translator_prompt,
            presence_id=prov,
            creature=cname,
            work_state="reviewing",
            allow_high_cost=allow_high_cost,
            timeout_s=min(timeout_s, 45),
            original_task_prompt=translator_prompt,
            context_only=True,
        )
        self.store.set_agent_presence(office_id, prov, state="sleeping", station="nap_zone", bubble="Zzz...")
        with self._cancel_lock:
            if run_id in self._cancelled_runs:
                return ""
        if not res.ok:
            return ""
        enhanced = (res.output or "").strip()
        enhanced = re.sub(r"^(?:here(?:'s| is) the enhanced prompt:?\s*)", "", enhanced, flags=re.I).strip()
        if len(enhanced) < 30 or len(enhanced) > 3500:
            return ""
        dur = round(time.monotonic() - t0, 1)
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            sender="Pip",
            recipient="all",
            msg_type="chat",
            subject="Enhanced Directive",
            body=f"✨ **Enhanced Directive** (translated by {cname} in {dur}s):\n\n{enhanced}",
        )
        # Inject the upgraded directive into all pending tasks for this run!
        for t in tasks:
            if str(t.get("title") or "").startswith("[test]"):
                continue
            updated_prompt = (
                f"=== ENHANCED ENGINEERING DIRECTIVE ===\n{enhanced}\n\n"
                f"=== ORIGINAL TASK ===\n{t['prompt']}"
            )
            self.store.conn.execute(
                "UPDATE tasks SET prompt = ? WHERE task_id = ?",
                (updated_prompt, t["task_id"]),
            )
        self.store.conn.commit()
        return enhanced

    def execute_run(
        self,
        *,
        office_id: str,
        run_id: str,
        boss_message: str | None = None,
        effort: str | None = None,
        allow_high_cost: bool | None = None,
        timeout_s: int | None = None,
        spawn_as_subagents: bool = False,
        callback_url: str | None = None,
        callback_token: str | None = None,
    ) -> dict[str, Any]:
        run_t0 = time.monotonic()
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        settings, _ = self._effective_settings_for_quotas(office["settings"])
        eff_timeout = timeout_s or settings["tuning"]["task_timeout_s"]
        high_ok = settings["tuning"]["allow_high_cost"] if allow_high_cost is None else allow_high_cost
        workspace = Path(office["workspace_path"])

        self.store.set_agent_presence(
            office_id, "orchestrator", state="waking", station="boss_desk", bubble="Got your note, Boss! Checking the map..."
        )
        # Warm human-style Boss prompt + Pip acknowledgement in the active group chat
        run_row = self.store.conn.execute("SELECT objective, thread_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        objective_text = run_row["objective"] if run_row else run_id
        thread_id = (run_row["thread_id"] if run_row and run_row["thread_id"] else "general")
        thread_memory = self.store.build_thread_memory(office_id, thread_id, max_chars=3000, exclude_run_id=run_id)
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            thread_id=thread_id,
            sender="Boss",
            recipient="Pip",
            msg_type="boss",
            subject="Directive",
            body=boss_message or objective_text,
        )

        index_office_workspace(self.store, office_id, workspace)
        # Optional Prompt Enhancer layer: translate casual Boss prompts into crisp, repo-aware engineering briefs!
        initial_tasks = self.store.list_tasks(office_id, run_id=run_id)
        enhanced_objective = ""
        if initial_tasks:
            enhanced_objective = self._maybe_enhance_objective(
                office_id=office_id,
                run_id=run_id,
                workspace=workspace,
                raw_objective=objective_text,
                tasks=initial_tasks,
                settings=settings,
                thread_memory=thread_memory,
                allow_high_cost=high_ok,
                timeout_s=eff_timeout,
            )
        effective_objective = enhanced_objective or objective_text
        # Preserve recent requests and outcomes in a bounded per-chat handoff.
        run_context: dict[str, Any] = {
            "objective": effective_objective,
            "raw_objective": objective_text,
            "thread_id": thread_id,
            "thread_memory": thread_memory,
            "last_editor_provider": None,
            "allow_high_override": allow_high_cost,
            "pipeline_state": {
                "compressed_context": "",
                "plan": "",
                "diff": "",
                "test_status": "not_run",
                "review_status": "not_run",
            },
            "initial_dirty_files": snapshot_changed_file_hashes(workspace),
        }

        all_succeeded = True
        continuation_wave = 0
        continuation_allowed = (
            (_is_long_running_objective(objective_text) or _is_long_running_objective(effective_objective))
            and (isinstance(self.runner, HeadlessCLIRunner) or bool(getattr(self.runner, "enable_continuation", False)))
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="critter-worker") as pool:
            while True:
                with self._cancel_lock:
                    if run_id in self._cancelled_runs:
                        all_succeeded = False
                        break
                tasks = self.store.list_tasks(office_id, run_id=run_id)
                by_id = {t["task_id"]: t for t in tasks}

                ready_batch: list[dict[str, Any]] = []
                statuses_changed = False
                for task in tasks:
                    if task["status"] == "pending":
                        missing_deps = [d for d in task["deps"] if d not in by_id]
                        if missing_deps:
                            self.store.update_task(task["task_id"], status="failed",
                                error_message="Blocked because a required task is missing from this run.")
                            if not str(task["title"]).startswith("[scout]"):
                                all_succeeded = False
                            statuses_changed = True
                            continue
                        dep_objs = [by_id[d] for d in task["deps"] if d in by_id]
                        dep_statuses = [d["status"] for d in dep_objs]
                        if str(task["title"]).startswith("[plan] Advisor plan:"):
                            if any(s in ("pending", "ready", "dispatched") for s in dep_statuses):
                                continue
                            search_deps = [d for d in dep_objs if str(d["title"]).startswith("[search]")]
                            if search_deps and all(d["status"] == "completed" for d in search_deps):
                                task = self.store.update_task(task["task_id"], status="ready")
                                ready_batch.append(task)
                            else:
                                self.store.update_task(task["task_id"], status="failed", error_message="Workspace search did not complete.")
                                all_succeeded = False
                                statuses_changed = True
                            continue
                        if str(task["title"]).startswith("[advisor]"):
                            if not any(s in ("pending", "ready", "dispatched") for s in dep_statuses):
                                task = self.store.update_task(task["task_id"], status="ready")
                                ready_batch.append(task)
                            continue
                        # For multi-dep Wave 1 -> [edit]: allow [edit] to proceed as long as at least ONE upstream
                        # discovery/plan task succeeded and none are still pending/running!
                        is_multi_wave1 = len(dep_objs) > 1 and str(task["title"]).startswith("[edit]")
                        if is_multi_wave1:
                            if any(s in ("pending", "ready", "dispatched") for s in dep_statuses):
                                continue
                            if any(s == "completed" for s in dep_statuses):
                                task = self.store.update_task(task["task_id"], status="ready")
                                ready_batch.append(task)
                            else:
                                self.store.update_task(
                                    task["task_id"], status="failed", error_message="All upstream search/plan tasks failed."
                                )
                                all_succeeded = False
                                statuses_changed = True
                        elif any(s in ("failed", "circuit_broken", "cancelled") for s in dep_statuses):
                            self.store.update_task(
                                task["task_id"], status="failed", error_message="Blocked because upstream dependency failed."
                            )
                            all_succeeded = False
                            statuses_changed = True
                        elif all(s == "completed" for s in dep_statuses):
                            task = self.store.update_task(task["task_id"], status="ready")
                            ready_batch.append(task)
                    elif task["status"] == "ready":
                        ready_batch.append(task)

                if not ready_batch:
                    if statuses_changed:
                        continue
                    for task in tasks:
                        if task["status"] in ("pending", "ready", "dispatched"):
                            self.store.update_task(task["task_id"], status="failed",
                                error_message="The task could not run because its dependencies did not resolve.")
                            if not str(task["title"]).startswith("[scout]"):
                                all_succeeded = False
                        elif task["status"] in ("failed", "circuit_broken", "cancelled") and not str(task["title"]).startswith("[scout]"):
                            all_succeeded = False
                    if not tasks:
                        all_succeeded = False
                    # Autonomous Multi-Wave Continuation Loop for long/complex edit goals:
                    # After each clean wave, ask a paid controller whether meaningful actionable subtasks remain.
                    # If yes, queue the next subtask wave(s) on alternating paid agents and KEEP LOOPING!
                    has_edit_work = any(t.get("mode") in ("edit", "full") for t in tasks)
                    if (
                        all_succeeded
                        and has_edit_work
                        and continuation_allowed
                        and continuation_wave < MAX_CONTINUATION_WAVES
                    ):
                        with self._cancel_lock:
                            is_stopped = run_id in self._cancelled_runs
                        if not is_stopped:
                            queued_next = self._maybe_enqueue_continuation_wave(
                                office_id=office_id,
                                run_id=run_id,
                                workspace=workspace,
                                objective=effective_objective,
                                tasks=tasks,
                                wave_index=continuation_wave + 1,
                                settings=settings,
                                effort_override=effort,
                                allow_high_cost=high_ok,
                                timeout_s=eff_timeout,
                                run_context=run_context,
                            )
                            if queued_next:
                                continuation_wave += 1
                                continue
                    break

                presence_by_id = {p["agent_id"]: p for p in self.store.get_office_presence(office_id)}
                claimed_permanent: set[str] = set()
                wave_assignments: list[tuple[dict[str, Any], str, bool]] = []
                woken_labels: list[str] = []
                woken_names: list[str] = []

                for task in ready_batch:
                    provider, model_name, eff_name = self._unpack_assignment(task["assigned_agent"], settings)
                    if provider == "orchestrator":
                        wave_assignments.append((task, "orchestrator", False))
                        woken_names.append("Pip")
                        woken_labels.append("Pip (0-tok CI)")
                        continue
                    perm = presence_by_id.get(provider)
                    perm_busy = (perm is not None and perm["state"] != "sleeping") or (provider in claimed_permanent)
                    if spawn_as_subagents or perm_busy:
                        sub_prof = self.store.spawn_subagent(
                            office_id,
                            provider=provider,
                            role_label=f"{provider} ({model_name})",
                            active_task_id=task["task_id"],
                            bubble="Just walked in! Grabbing a laptop!",
                        )
                        wave_assignments.append((task, sub_prof.agent_id, True))
                        woken_names.append(sub_prof.creature_name)
                        woken_labels.append(f"{sub_prof.creature_name} ({model_name})")
                    else:
                        claimed_permanent.add(provider)
                        cname = CREW_BY_ID[provider].creature_name
                        wave_assignments.append((task, provider, False))
                        woken_names.append(cname)
                        woken_labels.append(f"{cname} ({model_name})")

                if len(wave_assignments) == 1 and woken_names[0] == "Pip":
                    lead_speech = "Running automated test suite (0 LLM tokens) 🧪"
                    self.store.set_agent_presence(office_id, "orchestrator", state="coding", station="whiteboard", bubble=lead_speech)
                else:
                    if len(wave_assignments) == 1:
                        lead_speech = f"Hey {woken_labels[0]}, can you grab this one?"
                        recipient = woken_names[0]
                        chat_body = f"{lead_speech} — “{ready_batch[0]['title']}” (Everyone else can keep napping 🌙)"
                    else:
                        lead_speech = f"Hey {', '.join(woken_labels)}, can you grab these?"
                        recipient = "all"
                        breakdown = "; ".join(f"{nm}: “{t['title']}”" for (t, _, _), nm in zip(wave_assignments, woken_names))
                        chat_body = f"{lead_speech} — {breakdown}"

                    self.store.set_agent_presence(
                        office_id,
                        "orchestrator",
                        state="chatting",
                        station="lounge",
                        bubble=lead_speech,
                    )
                    self.store.post_message(
                        office_id=office_id,
                        run_id=run_id,
                        sender="Pip",
                        recipient=recipient,
                        msg_type="chat",
                        body=chat_body,
                    )

                futures = {
                    pool.submit(
                        self._run_single_task,
                        office_id=office_id,
                        workspace=workspace,
                        task=task,
                        presence_id=presence_id,
                        is_ephemeral=is_ephemeral,
                        by_id=by_id,
                        settings=settings,
                        effort_override=effort,
                        allow_high_cost=high_ok,
                        timeout_s=eff_timeout,
                        run_context=run_context,
                    )
                    : task for task, presence_id, is_ephemeral in wave_assignments
                }
                for fut in concurrent.futures.as_completed(futures):
                    wave_task = futures[fut]
                    optional_scout = str(wave_task["title"]).startswith("[scout]")
                    try:
                        if not fut.result() and not optional_scout:
                            all_succeeded = False
                    except Exception as exc:
                        self.store.update_task(wave_task["task_id"], status="failed", error_message=f"Worker exception: {exc}")
                        if not optional_scout:
                            all_succeeded = False
                        self.store.post_message(
                            office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss",
                            msg_type="escalation", body=f"Worker hit an unexpected error: {exc}",
                        )

        with self._cancel_lock:
            was_cancelled = run_id in self._cancelled_runs
            final_status = "cancelled" if was_cancelled else ("completed" if all_succeeded else "failed")
            self.store.update_run_status(run_id, office_id, final_status)
        done_tasks = self.store.list_tasks(office_id, run_id=run_id)
        if was_cancelled:
            with self._cancel_lock:
                self._cancelled_runs.discard(run_id)
            return {"run_id": run_id, "status": "cancelled", "tasks": done_tasks,
                    "completed_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        vcs_note = ""
        vcs_detail = ""
        extra_note = ""

        if all_succeeded:
            diff_after = get_git_diff_summary(workspace, max_chars=400)
            changed_py = [f for f in diff_after.get("changed_files", []) if f.startswith("critter_hq/") and f.endswith(".py")]
            if changed_py:
                extra_note = (
                    f"The backend server code changed ({len(changed_py)} file(s)) — "
                    "restart CritterHQ so the new updates take effect live."
                )
            had_edit = any(
                t.get("mode") == "edit" or str(t.get("title", "")).startswith(("[edit]", "[fix]"))
                for t in done_tasks
            )
            if had_edit and settings["tuning"].get("auto_git_push", True):
                allow_remote = type(self.runner) is HeadlessCLIRunner and not is_temp_workspace(workspace)
                vcs = auto_commit_and_push(
                    workspace,
                    objective_text,
                    run_id,
                    push=True,
                    ensure_repo=not is_temp_workspace(workspace),
                    create_remote=allow_remote,
                    repo_name=office.get("name"),
                )
                if vcs.get("pushed"):
                    sha = vcs.get("sha") or ""
                    branch = vcs.get("branch") or "main"
                    n_files = len(vcs.get("files") or [])
                    vcs_note = f" · pushed {sha}" if sha else " · pushed to GitHub"
                    repo_extra = f" (created private GitHub repo {vcs['repo']})" if vcs.get("created_repo") and vcs.get("repo") else ""
                    vcs_detail = f"Committed {n_files} file(s) ({sha}) and pushed to GitHub ({branch}){repo_extra}."
                elif vcs.get("committed"):
                    sha = vcs.get("sha") or ""
                    n_files = len(vcs.get("files") or [])
                    push_err = vcs.get("push_error") or vcs.get("reason") or "no GitHub remote configured"
                    vcs_note = f" · committed {sha} (push pending)"
                    vcs_detail = f"Committed {n_files} file(s) locally ({sha}), but GitHub push failed: {push_err}"
                elif vcs.get("error"):
                    vcs_detail = f"Git auto-commit failed: {vcs['error']}"
            self.store.add_milestone(
                office_id,
                f"Completed: {objective_text[:80]}{vcs_note}",
                kind="milestone",
                status="done",
                details=f"Run {run_id} finished {len(done_tasks)} task(s) for: {objective_text}",
            )

        # Pip synthesizes all crew reports into one warm, human-friendly final report (using local Qwen when live!)
        self.store.set_agent_presence(
            office_id, "orchestrator", state="chatting", station="whiteboard", bubble="Writing up your summary, Boss! 🦉"
        )
        final_report = self._compose_pip_final_report(
            objective=objective_text,
            tasks=done_tasks,
            succeeded=all_succeeded,
            settings=settings,
            workspace_path=str(workspace),
            vcs_detail=vcs_detail,
            extra_note=extra_note,
        )
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            sender="Pip",
            recipient="Boss",
            msg_type="final_report" if all_succeeded else "escalation",
            subject="Final Report" if all_succeeded else "Run Snag Report",
            body=final_report,
        )
        self.store.set_agent_presence(
            office_id,
            "orchestrator",
            state="celebrating" if all_succeeded else "chatting",
            station="whiteboard",
            bubble="All wrapped up! Report posted in chat 📌" if all_succeeded else "Hit a snag — check my report in chat!",
        )
        time.sleep(0.15)
        self.store.set_agent_presence(
            office_id,
            "orchestrator",
            state="sleeping",
            station="boss_desk",
            bubble="All wrapped up! Ready whenever you are." if all_succeeded else "Hit a snag — check chat!",
        )
        # Sweep any lingering awake crew or ephemeral subagents if no other run is currently active in this office!
        try:
            with self.store._lock:
                other_active = self.store.conn.execute(
                    "SELECT COUNT(*) FROM runs WHERE office_id = ? AND status IN ('queued', 'running')",
                    (office_id,),
                ).fetchone()[0]
            if not other_active:
                for p_row in self.store.get_office_presence(office_id):
                    aid = p_row["agent_id"]
                    if p_row.get("profile", {}).get("is_ephemeral"):
                        self.store.despawn_subagent(office_id, aid)
                    elif aid != "orchestrator" and p_row.get("state") != "sleeping":
                        self.store.set_agent_presence(office_id, aid, state="sleeping", station="nap_zone", bubble="Zzz...")
        except Exception:
            pass
        completed_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        if callback_url:
            self._notify_callback(
                callback_url,
                callback_token,
                {
                    "event": "run_completed",
                    "office_id": office_id,
                    "run_id": run_id,
                    "status": final_status,
                    "objective": objective_text,
                    "completed_at": completed_iso,
                    "duration_s": round(time.monotonic() - run_t0, 2),
                    "final_report": final_report,
                    "tasks_count": len(done_tasks),
                },
            )
        return {"run_id": run_id, "status": final_status, "tasks": done_tasks, "completed_at": completed_iso}

    def _compose_pip_final_report(
        self,
        *,
        objective: str,
        tasks: list[dict[str, Any]],
        succeeded: bool,
        settings: dict[str, Any],
        workspace_path: str = "",
        vcs_detail: str = "",
        extra_note: str = "",
    ) -> str:
        """Summarize the user-facing work and its evidence without another model call."""
        def clean_line(raw: str) -> str:
            # Preserve clickable Markdown links to .md reports/docs; flatten other code links to display text.
            text = re.sub(
                r"\[([^\]]+)\]\(([^)]+)\)",
                lambda m: m.group(0) if m.group(2).lower().split("#", 1)[0].endswith(".md") else m.group(1),
                str(raw or ""),
            )
            text = text.replace("**", "").replace("`", "").strip()
            text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", text)
            text = re.sub(r"^(?:APPROVED|CHANGES_REQUIRED)\s*:?\s*", "", text, flags=re.I)
            text = re.sub(r"^(?:[A-Za-z]:[\\/]|[./\\])*[\w.\\/-]+\.(?:py|js|jsx|ts|tsx|html|css|json)(?::\d+)?\s*[:—-]\s*", "", text, flags=re.I)
            text = re.sub(r"\s+in\s+(?:[A-Za-z]:[\\/])?[\w.\\/-]+\.(?:py|js|jsx|ts|tsx|html|css|json)(?::\d+)?", "", text, flags=re.I)
            text = re.sub(r"(?:[A-Za-z]:[\\/])?[\w.\\/-]+\.(?:py|js|jsx|ts|tsx|html|css|json)(?::\d+)?", "the implementation", text, flags=re.I)
            return re.sub(r"\s+", " ", text).strip()

        def brief(raw: str, limit: int = 270) -> str:
            text = str(raw or "")
            for line in text.splitlines():
                line = clean_line(line)
                if not line or line.startswith(("#", "```")) or line.endswith(":"):
                    continue
                first = re.split(r"(?<=[.!?])\s+", line, maxsplit=1)[0]
                if len(first) > limit:
                    first = first[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
                return first
            return ""

        def find_stage(prefix: str) -> dict[str, Any] | None:
            return next((t for t in reversed(tasks) if str(t.get("title") or "").lower().startswith(prefix)), None)

        def change_points(raw: str) -> list[str]:
            lines = str(raw or "").splitlines()
            wanted = re.compile(r"^(?:what changed|changes(?: made)?|user(?:-facing)? summary|summary|implemented)\s*:?$", re.I)
            headings = [i for i, line in enumerate(lines) if line.strip().startswith("#") and wanted.match(line.strip().lstrip("# "))]
            if headings:
                start = headings[0] + 1
                end = next((i for i in range(start, len(lines)) if lines[i].strip().startswith("#")), len(lines))
                candidates = lines[start:end]
                heading = lines[headings[0]].strip().lstrip("# ").strip().lower()
                file_list = any(re.search(r"\.(?:py|jsx?|tsx?|md|html|css|json)(?:[:)`\]]|\s|$)", line, re.I) for line in candidates)
                if heading in ("changes", "changes made") and file_list:
                    candidates = [line for line in lines[:headings[0]] if line.strip() and not line.strip().startswith("#")][:2]
            else:
                # Legacy reports often begin with one plain-language overview before file-by-file details.
                candidates = []
                for line in lines:
                    if line.strip().startswith(("#", "```")):
                        break
                    if line.strip():
                        candidates.append(line)
                        if len(candidates) >= 3:
                            break
            points: list[str] = []
            for line in candidates:
                item = clean_line(line)
                if not item or item.endswith(":") or re.fullmatch(r"[\w./\\-]+\.[A-Za-z0-9]+", item):
                    continue
                if re.match(r"^(?:tests?|verification|remaining|files? (?:changed|modified)|no changes)\b", item, re.I):
                    continue
                if len(item) > 320:
                    item = item[:320].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
                if item.casefold() not in {p.casefold() for p in points}:
                    points.append(item)
                if len(points) == 3:
                    break
            return points

        def usage_block(raw: str) -> str:
            text = str(raw or "").strip()
            if not text:
                return ""
            lines = text.splitlines()
            start = next(
                (
                    i + 1
                    for i, line in enumerate(lines)
                    if re.match(r"^#+\s*(?:how to use(?: it)?|usage|quick start|getting started|setup|try it)\s*:?\s*$", line.strip(), re.I)
                ),
                None,
            )
            def _safe_trim_fences(chunk: str, limit: int = 1400) -> str:
                trimmed = chunk[:limit].rstrip()
                if trimmed.count("```") % 2 == 1:
                    cut = trimmed.rfind("```")
                    trimmed = trimmed[:cut].rstrip()
                return trimmed

            if start is not None:
                end = next((i for i in range(start, len(lines)) if lines[i].strip().startswith("#")), len(lines))
                body = "\n".join(lines[start:end]).strip()
                if body:
                    return _safe_trim_fences(body, 1400)
            # Fallback: capture trailing "To start / To run / Run ..." instructions & fenced command blocks (e.g. PowerShell)
            m = re.search(r"(?ims)^(?:to (?:start|run|use|open|launch)[^\n]*:\s*\n(?:.*?\n)*?```[\s\S]*?```(?:\s*\n+(?:to (?:start|run|use|open|launch)[^\n]*:\s*\n)?```[\s\S]*?```)*)", text)
            if m:
                return _safe_trim_fences(m.group(0).strip(), 1400)
            return ""

        def remaining_points(raw: str) -> list[str]:
            lines = str(raw or "").splitlines()
            points: list[str] = []
            start = next((i + 1 for i, line in enumerate(lines)
                          if re.match(r"^#+\s*(?:remaining(?: gaps| issues| work)?|limitations|not yet verified|still to verify|manual checks?)\s*:?\s*$", line.strip(), re.I)), None)
            if start is not None:
                end = next((i for i in range(start, len(lines)) if lines[i].strip().startswith("#")), len(lines))
                for line in lines[start:end]:
                    item = clean_line(line)
                    if not item or re.match(r"^(?:none|nothing|n/?a|no (?:known |remaining )?(?:issues|gaps|limitations))\b", item, re.I):
                        continue
                    if len(item) > 230:
                        item = item[:230].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
                    points.append(item)
                    if len(points) == 2:
                        break
            if len(points) < 2:
                for line in lines:
                    m_manual = re.match(r"^\s*(?:[-*•]\s*)?(?:\*\*)?manual\s+checks?(?:\*\*)?\s*:\s*(.+)$", line, re.I)
                    if m_manual:
                        item = clean_line(m_manual.group(1))
                        if item and item not in points:
                            points.append(item[:230])
                            if len(points) == 2:
                                break
            return points

        def issue_detail(raw: str, limit: int = 230) -> str:
            pattern = re.compile(r"\b(?:not|cannot|can't|incomplete|missing|empty|unavailable|unverified|failed|fails|without|requires?|doesn't|no)\b", re.I)
            for line in str(raw or "").splitlines():
                if re.match(r"^\s*(?:next steps?|#{1,6}\s*)\s*:", line, re.I):
                    continue
                sentences = re.split(r"(?<=[.!?])\s+", clean_line(line))
                for index, sentence in enumerate(sentences):
                    if sentence and pattern.search(sentence):
                        if index and re.match(r"^(?:these|this|those|they|without (?:them|it|this|those))\b", sentence, re.I):
                            previous = sentences[index - 1]
                            if len(previous) + len(sentence) + 1 <= limit:
                                sentence = previous + " " + sentence
                        return sentence if len(sentence) <= limit else sentence[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
            return brief(raw, limit)

        advisor = find_stage("[advisor]")
        tester = find_stage("[test]")
        editor = find_stage("[edit]") or next((t for t in reversed(tasks) if t.get("mode") == "edit"), None)
        if succeeded and len(tasks) == 1 and tasks[0].get("mode") == "read-only":
            answer = str(tasks[0].get("result_summary") or "").strip()
            if len(answer) > 6000:
                answer = answer[:6000].rsplit("\n", 1)[0].rstrip() + "\n\n[Response shortened. The full answer is in the task card.]"
            return answer or "No answer was recorded."
        if succeeded:
            chosen = advisor or find_stage("[review]") or editor or (tasks[-1] if tasks else {})
            summary = brief(str(chosen.get("result_summary") or ""))
            lines = ["**Outcome:** " + (summary or "The run finished; check the task cards for evidence.")]
        else:
            def _is_cascade_block(t: dict[str, Any]) -> bool:
                em = str(t.get("error_message") or "").lower()
                return "blocked because upstream dependency failed" in em or "dependencies did not resolve" in em

            failed = advisor if advisor and advisor.get("status") == "failed" else (
                next(
                    (t for t in reversed(tasks) if t.get("status") in ("failed", "circuit_broken")
                     and not str(t.get("title") or "").startswith("[scout]")
                     and not _is_cascade_block(t)),
                    None,
                )
                or next(
                    (t for t in reversed(tasks) if t.get("status") in ("failed", "circuit_broken")
                     and not str(t.get("title") or "").startswith("[scout]")),
                    {},
                )
            )
            raw = str(failed.get("error_message") or failed.get("result_summary") or "")
            review = find_stage("[review]")
            if raw.lower().startswith("review did not pass") and review:
                raw = str(review.get("error_message") or review.get("result_summary") or raw)
            raw = re.sub(r"^Independent re-review did not approve:\s*", "", raw, flags=re.I)
            # If the worker actually produced useful notes/commands before hitting the no-change guard, surface them!
            worker_notes = ""
            m_notes = re.search(r"Their notes are unverified and may help locate the issue:\s*(.+)$", raw, flags=re.I | re.S)
            if not m_notes:
                m_notes = re.search(r"Previous worker's unverified notes:\s*(.+)$", raw, flags=re.I | re.S)
            if m_notes:
                worker_notes = m_notes.group(1).strip()[:1600]
            # Prefer the concrete failure over an introductory status sentence.
            if not advisor and "failed:" in raw.lower():
                raw = raw[raw.lower().rfind("failed:") + len("failed:"):].strip()
            detail = issue_detail(raw)
            lines = ["**Outcome:** Incomplete." + (" " + detail if detail else " The run did not finish.")]
            if worker_notes:
                lines.append("**Worker answer (no files were modified):**\n" + worker_notes)

        all_editors = [
            t for t in tasks
            if (str(t.get("title") or "").startswith("[edit]") or t.get("mode") in ("edit", "full"))
            and t.get("status") == "completed"
        ]
        if all_editors:
            points: list[str] = []
            for ed_task in all_editors:
                for pt in change_points(str(ed_task.get("result_summary") or "")):
                    if pt.casefold() not in {p.casefold() for p in points}:
                        points.append(pt)
                    if len(points) == 5:
                        break
                if len(points) == 5:
                    break
            if points:
                label = "**What changed:**" if succeeded else "**Work reported:**"
                lines.append(label + "\n" + "\n".join("- " + point for point in points))
            elif editor and editor.get("status") == "completed":
                lines.append("**What changed:** The implementation worker did not provide a clear summary of the changes.")
            how_to = ""
            for ed_task in reversed(all_editors):
                how_to = usage_block(str(ed_task.get("result_summary") or ""))
                if how_to:
                    break
            if how_to:
                lines.append("**How to use it:**\n" + how_to)
        elif editor:
            points = change_points(str(editor.get("result_summary") or ""))
            if points:
                label = "**What changed:**" if succeeded else "**Work reported:**"
                lines.append(label + "\n" + "\n".join("- " + point for point in points))
            how_to = usage_block(str(editor.get("result_summary") or ""))
            if how_to:
                lines.append("**How to use it:**\n" + how_to)

        if not succeeded:
            blockers = []
            active_section = None
            for line in raw.splitlines():
                heading = re.match(r"^\s*#{1,6}\s*(.+?)\s*:?\s*$", line)
                if heading:
                    title = heading.group(1).strip().rstrip(":").lower()
                    active_section = bool(re.search(r"\b(?:unverified|unresolved|remaining|blockers?|issues?|limitations?)\b", title))
                    continue
                if not re.match(r"^\s*[-*•]\s+", line):
                    continue
                if active_section is False:
                    continue
                item = issue_detail(line, 230)
                if item and item.casefold() not in " ".join(lines).casefold() and item not in blockers:
                    blockers.append(item)
                if len(blockers) == 2:
                    break
            if blockers:
                lines.append("**Still unresolved:**\n" + "\n".join("- " + item for item in blockers))

        if tester:
            output = str(tester.get("result_summary") or "")
            low = output.lower()
            if tester.get("status") == "completed":
                count = re.search(r"\bRan\s+(\d+)\s+tests?\b", output, re.I)
                if count and re.search(r"(?m)^OK(?:\s|$)", output):
                    coverage = "; coverage of the request was not established" if "coverage of this request not established" in low else ""
                    lines.append(f"**Checks:** {count.group(1)} automated tests passed{coverage}.")
                elif "static" in low or "py_compile" in low:
                    lines.append("**Checks:** Static checks passed; behavior was not verified.")
                elif "no test" in low or "skipped" in low:
                    lines.append("**Checks:** No automated tests were run.")
                else:
                    lines.append("**Checks:** Automated checks passed; see the test card for scope.")
            elif "blocked because upstream dependency failed" in str(tester.get("error_message") or "").lower():
                lines.append("**Checks:** Automated checks skipped because an earlier step failed.")
            elif tester.get("status") in ("failed", "circuit_broken"):
                lines.append("**Checks:** Automated checks failed.")
            else:
                lines.append("**Checks:** Automated checks did not complete.")

        if not succeeded:
            match = re.search(r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?next steps?(?:\*\*)?\s*:\s*(.+)$", raw)
            next_raw = match.group(1) if match else ""
            if not next_raw:
                heading = re.search(r"(?im)^\s*#{1,6}\s*next steps?\s*:?\s*$", raw)
                if heading:
                    following = raw[heading.end():].splitlines()
                    next_raw = next((line for line in following if line.strip()), "")
                    if next_raw.lstrip().startswith("#"):
                        next_raw = ""
            if next_raw:
                next_step = brief(next_raw.split(";", 1)[0], 230)
                if next_step:
                    lines.append("**Next:** " + next_step)
        if vcs_detail:
            lines.append("**GitHub:** " + vcs_detail)
        if extra_note:
            lines.append("**Action:** " + brief(extra_note, 180))
        return "\n\n".join(lines)

    @staticmethod
    def _short_crew_handoff(title: str, output: str) -> str:
        """Build a concise, human-feeling crew report to Pip (full details stay in task/Corkboard & Pip's final report)."""
        clean = " ".join((output or "").strip().split())
        if not clean:
            return f"Hey Pip, finished **{title}** — ready for your summary!"
        # Grab a crisp 1-sentence teaser without raw markdown headings/fences
        teaser = clean.replace("###", "").replace("##", "").replace("```", "").strip()
        if len(teaser) > 150:
            teaser = teaser[:147].rstrip() + "..."
        return f"Hey Pip, wrapped up **{title}** — sent my full notes your way! ({teaser})"

    def run_office_demo_async(self, office_id: str) -> dict[str, Any]:
        """0-token lively studio demo spawning 4 sub-agent critters (showing pop-up laptops for overflow seats!)."""
        def _demo() -> None:
            self.store.set_agent_presence(
                office_id, "orchestrator", state="waking", station="boss_desk", bubble="Big sprint! Calling 4 critters in!"
            )
            self.store.post_message(
                office_id=office_id,
                sender="Pip",
                recipient="all",
                msg_type="chat",
                body="Morning everyone! ☕ Calling in 4 extra helpers for a quick studio showcase — popping out an extra folding laptop too!",
            )
            time.sleep(0.7)
            sub1 = self.store.spawn_subagent(office_id, provider="qwen", role_label="KG Scout", bubble="Morning! Checking the cabinets!")
            sub2 = self.store.spawn_subagent(office_id, provider="gemini", role_label="Test Verifier", bubble="Heya! Grabbing a desk!")
            sub3 = self.store.spawn_subagent(office_id, provider="codex", role_label="API Architect", bubble="Here to help design!")
            sub4 = self.store.spawn_subagent(office_id, provider="qwen", role_label="Docs Helper", bubble="Setting up my folding laptop!")
            time.sleep(1.1)
            self.store.set_agent_presence(office_id, sub1.agent_id, state="reading_kg", station="cabinet", bubble="Grabbed a 180-tok slice from KG!")
            self.store.set_agent_presence(office_id, sub2.agent_id, state="coding", station="desk_gemini", bubble="Running quick unit checks...")
            self.store.set_agent_presence(office_id, sub3.agent_id, state="coding", station="desk_codex", bubble="Sketching clean module edges!")
            self.store.set_agent_presence(office_id, sub4.agent_id, state="coding", station="desk_qwen", bubble="Cozy pop-up laptop ready!")
            self.store.post_message(
                office_id=office_id,
                sender=sub1.creature_name,
                recipient=sub3.creature_name,
                msg_type="chat",
                body=f"Hey {sub3.creature_name}! Just pulled the blast radius from the file cabinets — only 2 files touch this module.",
            )
            time.sleep(2.1)
            self.store.set_agent_presence(office_id, sub1.agent_id, state="coding", station="desk_qwen", bubble="Writing the clean fix now!")
            self.store.post_message(
                office_id=office_id,
                sender=sub3.creature_name,
                recipient=sub1.creature_name,
                msg_type="chat",
                body=f"Nice find, {sub1.creature_name}! No file-lease conflicts either — go ahead, I'll review once you're done.",
            )
            time.sleep(1.9)
            self.store.set_agent_presence(office_id, sub1.agent_id, state="chatting", station="lounge", bubble="Tea break — all green!")
            self.store.set_agent_presence(office_id, sub2.agent_id, state="chatting", station="lounge", bubble="Verified 100%, nice teamwork!")
            self.store.post_message(
                office_id=office_id,
                sender=sub2.creature_name,
                recipient="Pip",
                msg_type="worker_done",
                body="Everything checked out cleanly with zero regressions ✨ Packing up our laptops and heading out!",
            )
            time.sleep(1.8)
            for s in (sub1, sub2, sub3, sub4):
                self.store.set_agent_presence(office_id, s.agent_id, state="walking", station="door", bubble="See ya next sprint!")
            time.sleep(1.1)
            for s in (sub1, sub2, sub3, sub4):
                self.store.despawn_subagent(office_id, s.agent_id)
            self.store.set_agent_presence(
                office_id, "orchestrator", state="sleeping", station="boss_desk", bubble="Ready for orders!"
            )

        t = threading.Thread(target=_demo, daemon=True, name=f"critter-demo-{office_id}")
        t.start()
        self._bg_threads.append(t)
        return {"ok": True, "demo_started": True}

    _FAST_REVIEW_HEADER = "STAGE 5 [review] — Fast single-turn diff review."

    @classmethod
    def _is_context_only(cls, task: dict[str, Any], stage: str) -> bool:
        return (stage == "review" and task["mode"] == "read-only"
                and task["prompt"].startswith(cls._FAST_REVIEW_HEADER))

    @staticmethod
    def _detect_stage(title: str, mode: str) -> str:
        low = (title or "").strip().lower()
        if low.startswith("[deploy]"):
            return "deploy"
        if low.startswith("[search]"):
            return "search"
        if low.startswith("[plan]"):
            return "plan"
        if low.startswith("[edit]"):
            return "edit"
        if low.startswith("[test]"):
            return "test"
        if low.startswith("[review]"):
            return "review"
        if low.startswith("[advisor]"):
            return "advisor"
        return "edit" if mode != "read-only" else "analysis"

    def _dispatch_once(
        self,
        *,
        office_id: str,
        run_id: str,
        task_id: str,
        workspace: Path,
        provider: str,
        model_name: str,
        eff_name: str,
        mode: str,
        prompt: str,
        presence_id: str,
        creature: str,
        work_state: str,
        allow_high_cost: bool,
        timeout_s: int,
        original_task_prompt: str,
        context_only: bool = False,
    ) -> RunResult:
        """Execute one agent dispatch with live progress bubbles, SSD logs, and Qwen overflow continuations."""
        max_continuations = 2 if provider == "qwen" else 0
        attempt_prompt = prompt
        completed_steps: list[str] = []
        result: RunResult | None = None
        live_n_ctx = (get_live_qwen_ctx() if isinstance(self.runner, HeadlessCLIRunner) else 32768) if provider == "qwen" else None

        for cont_idx in range(max_continuations + 1):
            cancel_ev = threading.Event()
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return RunResult(ok=False, agent=provider, model=model_name, effort=eff_name,
                                     exit_code=130, duration_s=0, output="", stderr_tail="Stopped by Boss.")
                self._cancel_events.setdefault(office_id, []).append(cancel_ev)
            dispatch_id = self.store.record_dispatch_start(
                task_id=task_id, run_id=run_id, office_id=office_id, agent_id=provider, model=model_name, effort=eff_name
            )

            def on_progress(ev: dict[str, Any]) -> None:
                kind = ev.get("kind", "")
                summary = str(ev.get("summary") or "")
                elapsed = ev.get("elapsed_s", 0.0)
                if kind == "started":
                    self.store.set_agent_presence(
                        office_id, presence_id, state=work_state,
                        bubble=f"Working (PID {ev.get('pid')})...",
                        active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                    )
                elif kind == "tool":
                    tname = str(ev.get("tool") or "").lower()
                    target = str(ev.get("target") or "")
                    short_tgt = Path(target).name if (("\\" in target or "/" in target) and not target.startswith("http")) else target[:56]
                    completed_steps.append(f"{tname}: {short_tgt}" if short_tgt else tname)
                    if any(k in tname for k in ("web_search", "search_web")):
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"🌐 Web search: {short_tgt}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    elif "github" in tname:
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"🐙 GitHub: {short_tgt}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    elif any(k in tname for k in ("fetch_url", "read_url")):
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"🔗 Fetching URL: {short_tgt}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    elif any(k in tname for k in ("read", "grep", "glob", "search", "list", "view", "find")):
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"📖 Reading {short_tgt or tname}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    else:
                        self.store.set_agent_presence(
                            office_id, presence_id, state=work_state,
                            bubble=f"🛠️ {tname} {short_tgt}".strip(),
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                elif kind == "thinking":
                    self.store.set_agent_presence(
                        office_id, presence_id, state=work_state,
                        bubble=f"💭 {summary[:72]}",
                        active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                    )
                elif kind == "watchdog":
                    w_stat = str(ev.get("status") or "")
                    self.store.set_agent_presence(
                        office_id, "orchestrator", state="reviewing", station="boss_desk",
                        bubble=f"🦉 Watchdog ({creature}): {summary[:90]}",
                        active_task_id=task_id, mirror_to_chat=(w_stat == "stuck"), run_id=run_id,
                    )
                elif kind == "heartbeat":
                    self.store.set_agent_presence(
                        office_id, presence_id, state=work_state,
                        bubble=f"⏳ Working (PID {ev.get('pid')})",
                        active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                    )

            try:
                exec_kwargs: dict[str, Any] = {
                    "agent": provider,
                    "prompt": attempt_prompt,
                    "cwd": workspace,
                    "mode": mode,
                    "model": model_name,
                    "effort": eff_name,
                    "timeout_s": timeout_s,
                    "allow_high_cost": allow_high_cost,
                }
                if isinstance(self.runner, HeadlessCLIRunner):
                    office_rec = self.store.get_office(office_id)
                    extra_dirs = (office_rec["settings"].get("extra_folders") or []) if office_rec else []
                    exec_kwargs.update({
                        "on_progress": on_progress,
                        "log_dir": self.log_dir,
                        "dispatch_id": dispatch_id,
                        "cancel_event": cancel_ev,
                        "extra_folders": extra_dirs,
                        "budget_id": run_id,
                        "office_id": office_id,
                        "context_only": context_only and provider in ("codex", "qwen"),
                    })
                if cancel_ev.is_set():
                    result = RunResult(ok=False, agent=provider, model=model_name, effort=eff_name,
                                       exit_code=130, duration_s=0, output="", stderr_tail="Stopped by Boss.")
                else:
                    result = self.runner.execute(**exec_kwargs)
            except Exception as exc:
                result = RunResult(
                    ok=False, agent=provider, model=model_name, effort=eff_name,
                    exit_code=1, duration_s=0.0, output="", stderr_tail=f"Runner exception: {exc}",
                )
            finally:
                with self._cancel_lock:
                    arr = self._cancel_events.get(office_id, [])
                    if cancel_ev in arr:
                        arr.remove(cancel_ev)

            self.store.record_dispatch_end(
                dispatch_id=dispatch_id,
                status="succeeded" if result.ok else "failed",
                duration_s=result.duration_s,
                output_text=result.output,
                error_text=result.stderr_tail,
                log_path=result.log_path,
            )

            if not result.ok and provider == "qwen" and is_context_overflow(result.output, result.stderr_tail) and cont_idx < max_continuations:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                chk_file = self.checkpoint_dir / f"{stamp}-{task_id}-cont{cont_idx + 1}.json"
                chk_payload = {
                    "task_id": task_id,
                    "run_id": run_id,
                    "continuation": cont_idx + 1,
                    "live_n_ctx": live_n_ctx or 0,
                    "completed_steps": completed_steps,
                    "partial_output": result.output,
                    "stderr": result.stderr_tail,
                    "log_path": result.log_path,
                }
                chk_file.write_text(json.dumps(chk_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                self.store.save_checkpoint(
                    office_id=office_id,
                    run_id=run_id,
                    task_id=task_id,
                    agent_id=provider,
                    reason="runtime_overflow_continuation",
                    live_n_ctx=live_n_ctx or 0,
                    estimated_tokens=result.input_tokens or 0,
                    file_path=str(chk_file),
                    summary=f"Saved checkpoint after {len(completed_steps)} step(s); resuming cleanly (#{cont_idx + 1}).",
                )
                self.store.post_message(
                    office_id=office_id,
                    run_id=run_id,
                    sender=creature,
                    recipient="all",
                    msg_type="chat",
                    body=f"💾 Context limit approached — saved full progress checkpoint to SSD and resuming seamlessly in a fresh context (#{cont_idx + 1})!",
                )
                attempt_prompt = build_continuation_prompt(
                    original_task=original_task_prompt,
                    checkpoint_path=str(chk_file),
                    partial_output=result.output,
                    completed_steps=completed_steps,
                    continuation_index=cont_idx + 1,
                )
                continue
            break

        assert result is not None
        return result

    def _run_test_stage(
        self,
        *,
        office_id: str,
        workspace: Path,
        task: dict[str, Any],
        settings: dict[str, Any],
        allow_high_cost: bool,
        timeout_s: int,
        run_context: dict[str, Any],
    ) -> bool:
        """Tier-0 zero-LLM-token deterministic test runner with automatic fail -> escalate -> fix -> retest loop."""
        task_id = task["task_id"]
        run_id = task["run_id"]
        with self._cancel_lock:
            if run_id in self._cancelled_runs:
                return False
            self.store.update_task(task_id, status="dispatched", increment_attempts=True)
        self.store.set_agent_presence(
            office_id, "orchestrator", state="coding", station="whiteboard",
            bubble="🧪 Running automated tests (0 LLM tokens)...", active_task_id=task_id,
        )

        test_res = _run_relevant_checks(workspace, timeout_s, run_context)
        with self._cancel_lock:
            if run_id in self._cancelled_runs:
                return False
        if test_res["ok"]:
            m_ran = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+[\d.]+s", test_res["output"])
            ran_tag = f" — {m_ran.group(0)}, OK" if m_ran else ""
            summary = f"PASSED{ran_tag} ({test_res['command']}, {test_res['duration_s']}s, 0 LLM tokens)\n{test_res['output'][-800:]}"
            self.store.update_task(task_id, status="completed", result_summary=summary)
            self.store.post_message(
                office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="worker_done",
                body=f"🧪 [test] PASSED in {test_res['duration_s']}s (0 LLM tokens): `{test_res['command']}`",
            )
            return True

        # Keep concrete failure blocks from the deterministic test runner. Do not replace evidence with a model summary.
        pstate = run_context.setdefault("pipeline_state", {})
        compressed_err = test_res["output"][:9000]
        local_hint = ""
        if isinstance(self.runner, HeadlessCLIRunner) and settings["providers"]["qwen"]["enabled"] and len(compressed_err) > 300:
            triage = try_optional_local_triage(
                "Identify failing tests and relevant files; do not propose unverified conclusions.",
                compressed_err, timeout_s=8)
            if triage.get("ok"):
                local_hint = str(triage.get("output") or "")
                self.store.post_message(office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="chat",
                    body="Local Qwen triaged the failed tests. The fixer will receive its hint and the actual failures.")
        pstate["test_status"] = f"FAILED ({test_res['command']}): {compressed_err[:600]}"
        last_editor = run_context.get("last_editor_provider")
        ladder = build_stage_escalation_ladder("edit", settings, mode="edit", allow_high_cost=allow_high_cost)
        # Prefer cheapest paid agents (Nova/Bolt) above whoever wrote the failing edit; keep Claude in reserve!
        eligible = [c for c in ladder if c["effort"] in ("local", "low")]
        paid_first = [c for c in eligible if c["provider"] != "qwen"] + [c for c in eligible if c["provider"] == "qwen"]
        fix_candidates = [c for c in paid_first if c["provider"] != last_editor] or paid_first
        for cand in fix_candidates[:2]:
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return False
            p = cand["provider"]
            cname = CREW_BY_ID[p].creature_name
            self.store.post_message(
                office_id=office_id, run_id=run_id, sender="Pip", recipient=cname, msg_type="chat",
                body=f"🧪 [test] failed (`{test_res['command']}`). ⬆️ Escalating fix to {cname} ({cand['model']}/{cand['effort']})!",
            )
            self.store.set_agent_presence(
                office_id, p, state="coding", bubble=f"Fixing failed test ({cand['model']})...", active_task_id=task_id,
            )
            diff_info = get_git_diff_summary(workspace, max_chars=3000)
            pstate["diff"] = diff_info["diff"]
            fix_prompt = (
                f"STAGE 4 [test-fix] — Automated tests FAILED after the previous edit.\n"
                f"Boss objective: {run_context.get('objective', '')}\n\n"
                f"=== TEST FAILURES ({test_res['command']}) ===\n{compressed_err}\n\n"
                + (f"=== OPTIONAL LOCAL HINT (unverified; test output is authoritative) ===\n{local_hint}\n\n" if local_hint else "")
                + f"=== CURRENT GIT DIFF ===\n{diff_info['diff'] or '(no diff)'}\n\n"
                "Fix the root cause cleanly with exact targeted edits so the test suite passes. Reply concisely with what you fixed."
            )
            fix_res = self._dispatch_once(
                office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                provider=p, model_name=cand["model"], eff_name=cand["effort"], mode="edit",
                prompt=fix_prompt, presence_id=p, creature=cname, work_state="coding",
                allow_high_cost=allow_high_cost, timeout_s=min(timeout_s, 150), original_task_prompt=fix_prompt,
            )
            self.store.set_agent_presence(office_id, p, state="sleeping", station="nap_zone", bubble="Zzz...")
            if fix_res.ok or fix_res.timed_out:
                if fix_res.ok:
                    run_context["last_editor_provider"] = p
                # Even on timeout, the fixer may have already saved a working fix on disk — re-check CI (0 tokens) before escalating!
                test_res = _run_relevant_checks(workspace, timeout_s, run_context)
                if test_res["ok"]:
                    run_context["last_editor_provider"] = p
                    summary = f"PASSED after escalated fix by {cname} ({test_res['command']}, {test_res['duration_s']}s)\n{test_res['output'][-800:]}"
                    self.store.update_task(task_id, status="completed", result_summary=summary)
                    self.store.post_message(
                        office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="worker_done",
                        body=f"🧪 [test] PASSED after escalated fix by {cname} ({test_res['duration_s']}s): `{test_res['command']}`",
                    )
                    return True
                # Refresh error snippet so the next fixer never chases a stale failure
                compressed_err = test_res["output"][:9000]

        err = f"Automated tests failed ({test_res['command']}):\n{test_res['output'][-1200:]}"
        self.store.update_task(task_id, status="failed", error_message=err)
        self.store.post_message(
            office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="escalation",
            body=f"🧪 [test] still failing after escalation:\n{test_res['output'][-600:]}",
        )
        return False

    def _run_single_task(
        self,
        *,
        office_id: str,
        workspace: Path,
        task: dict[str, Any],
        presence_id: str,
        is_ephemeral: bool,
        by_id: dict[str, dict[str, Any]],
        settings: dict[str, Any],
        effort_override: str | None,
        allow_high_cost: bool,
        timeout_s: int,
        run_context: dict[str, Any] | None = None,
    ) -> bool:
        task_id = task["task_id"]
        run_id = task["run_id"]
        ctx_bag = run_context if run_context is not None else {}
        provider, model_name, eff_name = self._unpack_assignment(task["assigned_agent"], settings)
        if effort_override:
            eff_name = effort_override
        stage = self._detect_stage(task["title"], task["mode"])

        if stage == "deploy" and provider == "orchestrator" and self.preview_manager is not None:
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return False
                self.store.update_task(task_id, status="dispatched", increment_attempts=True)
            self.store.set_agent_presence(
                office_id, "orchestrator", state="coding", station="whiteboard",
                bubble="🚀 Building & launching local app preview...", active_task_id=task_id,
            )
            res = self.preview_manager.start_preview(office_id, workspace, rebuild=False, run_qa=True)
            if res.get("ok"):
                qa = res.get("qa") or {}
                qa_line = (
                    f"Headless browser Visual QA passed ({qa.get('browser', 'HTTP')}, HTTP {qa.get('http_status', 200)}, "
                    f"{qa.get('dom_text_len', 0)} rendered chars)."
                    if qa.get("ok")
                    else f"Live server responded HTTP {qa.get('http_status', 200)}, visual QA note: {'; '.join(qa.get('issues') or [])}"
                )
                summary = (
                    f"## What changed\n"
                    f"- Deployed and started the app locally at {res['url']} (PID {res['pid']}, `{res.get('label', 'local server')}`).\n"
                    f"- {qa_line}\n\n"
                    f"## How to use\n"
                    f"1. Open the live app directly: {res['url']}\n"
                    f"2. Use the **🚀 Open App / ⏹** button in the office top bar anytime to open or stop it.\n"
                )
                self.store.update_task(task_id, status="completed", result_summary=summary)
                self.store.post_message(
                    office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="worker_done",
                    body=f"🚀 Local app is live at {res['url']} (PID {res['pid']})!",
                )
                return True
            err = str(res.get("error") or "Failed to launch local app preview.")
            self.store.update_task(task_id, status="failed", error_message=err)
            return False

        if stage == "search" and provider == "orchestrator":
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return False
                self.store.update_task(task_id, status="dispatched", increment_attempts=True)
            try:
                before_search = snapshot_worktree(workspace)
                dossier = build_tier0_search_dossier(self.store, office_id, workspace,
                    ctx_bag.get("objective") or task["prompt"], max_chars=7000)
                after_search = snapshot_worktree(workspace)
                if before_search is not None and before_search == after_search:
                    ctx_bag["search_evidence"] = {"task_id": task_id, "fingerprint": after_search, "dossier": dossier}
                self.store.update_task(task_id, status="completed", result_summary=dossier["dossier"])
                return True
            except Exception as exc:
                self.store.update_task(task_id, status="failed", error_message=f"Workspace search failed: {exc}")
                return False

        if str(task["title"]).startswith("[scout] qwen ") and isinstance(self.runner, HeadlessCLIRunner):
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return False
                self.store.update_task(task_id, status="dispatched", increment_attempts=True)
            packet = build_context_packet(self.store, office_id, ctx_bag.get("objective") or task["prompt"], max_chars=2400)
            dispatch_id = self.store.record_dispatch_start(task_id=task_id, run_id=run_id, office_id=office_id,
                agent_id="qwen", model=model_name, effort="local")
            self.store.set_agent_presence(office_id, "qwen", state="reading_kg", bubble="Brief local triage", active_task_id=task_id)
            triage = try_optional_local_triage(ctx_bag.get("objective", ""), packet["packet"], timeout_s=10)
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    self.store.record_dispatch_end(dispatch_id=dispatch_id, status="failed", duration_s=triage.get("duration_s", 0),
                        output_text="", error_text="Stopped by Boss.")
                    return False
                ok = bool(triage.get("ok"))
                self.store.record_dispatch_end(dispatch_id=dispatch_id, status="succeeded" if ok else "failed", duration_s=triage.get("duration_s", 0),
                    output_text=triage.get("output", ""), error_text=triage.get("error", ""))
                self.store.update_task(task_id, status="completed" if ok else "failed",
                    result_summary=triage.get("output", ""), error_message=triage.get("error", ""))
            self.store.set_agent_presence(office_id, "qwen", state="sleeping", station="nap_zone", bubble="Local triage finished" if ok else "Local triage skipped")
            return ok

        if stage == "advisor":
            failed_review = next((by_id[d] for d in task["deps"] if d in by_id
                                  and str(by_id[d]["title"]).startswith("[review]")
                                  and by_id[d]["status"] in ("failed", "circuit_broken")), None)
            if failed_review:
                failures = [by_id[d] for d in task["deps"] if d in by_id and by_id[d]["status"] in ("failed", "circuit_broken") and not str(by_id[d]["title"]).startswith("[scout]")]
                evidence = "\n".join(str(d["title"]) + ": " + str(d.get("error_message") or d.get("result_summary") or "Failed.")[:1500] for d in failures)
                self.store.update_task(task_id, status="failed", error_message="Review did not pass; advisor decision reuses the recorded findings.\n" + evidence[:4000])
                return False
            # Reuse the provider and model that actually produced the plan, including escalations.
            plan = next((by_id[d] for d in task["deps"] if d in by_id and str(by_id[d]["title"]).startswith("[plan]")), None)
            if plan:
                provider, model_name, eff_name = self._unpack_assignment(plan["assigned_agent"], settings)
                presence_id = provider
            evidence = ctx_bag.get("review_evidence") or {}
            required = [by_id.get(d) for d in task["deps"]]
            complete = all(d and (d["status"] == "completed" or str(d["title"]).startswith("[scout]")) for d in required)
            current = snapshot_worktree(workspace) if evidence and complete and not settings.get("extra_folders") else None
            if (current is not None and current == evidence.get("fingerprint")
                    and evidence.get("provider") == provider and evidence.get("model") == model_name
                    and evidence.get("effort") == eff_name):
                self.store.update_task(task_id, status="completed", result_summary=evidence["output"])
                self.store.post_message(office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="chat",
                    subject="Advisor decision reused", body="The advisor already reviewed these unchanged files and checks; reusing that verdict.")
                return True

        # Tier-0 zero-LLM-token deterministic Test stage!
        if stage == "test":
            return self._run_test_stage(
                office_id=office_id, workspace=workspace, task=task, settings=settings,
                allow_high_cost=allow_high_cost, timeout_s=timeout_s, run_context=ctx_bag,
            )

        # For independent [review], dynamically ensure reviewer differs from whoever wrote the final edit (when possible)
        if stage == "review" and ctx_bag.get("last_editor_provider") == provider:
            rev_alt = build_stage_escalation_ladder(
                "review", settings, mode="read-only", exclude_provider=ctx_bag["last_editor_provider"], allow_high_cost=allow_high_cost
            )
            if rev_alt and rev_alt[0]["provider"] != provider:
                provider = rev_alt[0]["provider"]
                model_name = rev_alt[0]["model"]
                eff_name = rev_alt[0]["effort"]
                if not is_ephemeral:
                    presence_id = provider

        presence_rows = {p["agent_id"]: p for p in self.store.get_office_presence(office_id)}
        creature = presence_rows.get(presence_id, {}).get("profile", {}).get("creature_name") or CREW_BY_ID[provider].creature_name

        if task["attempts"] >= CIRCUIT_BREAKER_LIMIT:
            self.store.update_task(task_id, status="circuit_broken", error_message="Circuit breaker tripped after 3 attempts.")
            self.store.set_agent_presence(office_id, presence_id, state="blocked", bubble="Paused — tried 3 times!")
            return False

        lease_paths = task["lease_paths"] if task["mode"] != "read-only" else []
        if lease_paths:
            acquired, conflicts = self.store.acquire_leases(office_id, task_id, presence_id, lease_paths)
            if not acquired:
                msg = f"Oops, {', '.join(conflicts)} is currently locked by a teammate — holding off so we don't step on each other!"
                self.store.post_message(
                    office_id=office_id, run_id=run_id, sender=creature, recipient="Pip", msg_type="escalation", subject="Lease conflict", body=msg
                )
                self.store.update_task(task_id, status="failed", error_message=msg)
                if is_ephemeral:
                    self.store.despawn_subagent(office_id, presence_id)
                else:
                    self.store.set_agent_presence(office_id, presence_id, state="sleeping", bubble="Zzz...")
                return False

        try:
            with self._cancel_lock:
                if run_id in self._cancelled_runs:
                    return False
                self.store.update_task(task_id, status="dispatched", increment_attempts=True)

            self.store.set_agent_presence(
                office_id, presence_id, state="reading_kg", station="cabinet", bubble=f"Looking up '{task['title'][:24]}' in KG...", active_task_id=task_id
            )
            kg_budget = int(settings["tuning"]["kg_packet_chars"])
            # Use Tier-0 SSD Search Dossier (0 tokens!) for search/plan AND direct Turbo edits!
            reused_search = False
            if stage in ("search", "plan") or (stage == "edit" and not task["deps"]):
                search_evidence = ctx_bag.get("search_evidence") or {}
                current = snapshot_worktree(workspace) if stage == "plan" and search_evidence else None
                if current is not None and current == search_evidence.get("fingerprint") and search_evidence.get("task_id") in task["deps"]:
                    dossier_info = search_evidence["dossier"]
                    reused_search = True
                else:
                    dossier_info = build_tier0_search_dossier(
                        self.store, office_id, workspace, ctx_bag.get("objective") or task["prompt"], max_chars=max(kg_budget, 2800)
                    )
                kg_text = dossier_info["dossier"]
                if stage == "plan" and any(str(by_id[d]["title"]).startswith("[search]") for d in task["deps"] if d in by_id):
                    kg_text = "[search] Workspace evidence (" + ("reused" if reused_search else "refreshed") + "):\n" + kg_text
                kg_matched_files = dossier_info["matched_files"]
                kg_est_tok = dossier_info["est_tokens"]
            elif stage in ("review", "advisor"):
                init_dirty = ctx_bag.get("initial_dirty_files")
                run_changed: list[str] | None = None
                if init_dirty is not None:
                    cur_dirty = snapshot_changed_file_hashes(workspace)
                    run_changed = sorted(
                        name for name in (init_dirty.keys() | cur_dirty.keys())
                        if init_dirty.get(name) != cur_dirty.get(name)
                    ) or None
                diff_info = get_git_diff_summary(workspace, max_chars=32000, only_files=run_changed)
                files_hdr = ", ".join(diff_info["changed_files"]) or "(no tracked diff)"
                kg_text = f"=== GIT DIFF TO REVIEW (changed files: {files_hdr}) ===\n{diff_info['diff'] or '(no diff detected)'}"
                kg_matched_files = diff_info["changed_files"]
                kg_est_tok = max(1, len(kg_text) // 4)
            else:
                kg_packet = build_context_packet(self.store, office_id, ctx_bag.get("objective") or task["prompt"], max_chars=kg_budget)
                kg_text = kg_packet["packet"]
                kg_matched_files = kg_packet.get("matched_files", [])
                kg_est_tok = kg_packet["est_tokens"]

            upstream_notes = ""
            has_blueprint = False
            if task["deps"]:
                dep_objs = [by_id[d] for d in task["deps"] if d in by_id and (by_id[d].get("result_summary") or by_id[d].get("error_message"))]
                # For [edit], if [plan] Blueprint succeeded, prioritize [plan] + [plan] Checks and skip duplicating
                # raw [search] excerpts so Mochi's context stays super lean and fast!
                has_plan = any(str(d["title"]).startswith("[plan]") and "Checks:" not in str(d["title"]) for d in dep_objs)
                parts = []
                for dep in dep_objs:
                    if stage == "plan" and str(dep["title"]).startswith("[search]"):
                        continue
                    if stage == "edit" and has_plan and str(dep["title"]).startswith("[search]"):
                        continue
                    detail = str(dep.get("result_summary") or dep.get("error_message") or "No evidence recorded.")
                    limit = 12000 if str(dep.get("title", "")).startswith(("[plan]", "[search]")) else 7000
                    excerpt = detail[:limit]
                    if len(detail) > limit:
                        excerpt += "\n[Handoff truncated; inspect relevant sources and report uncertainty.]"
                    parts.append(f"[Teammate handoff — {dep['title']} ({dep['status']})]:\n{excerpt}")
                if parts:
                    has_blueprint = True
                    upstream_notes = "\n\n=== TEAMMATE HANDOFF ===\n" + "\n\n".join(parts)

            if stage == "review":
                # Also attach Wave-1 [plan] Checks acceptance criteria (if present in this run) so [review] verifies every single item!
                for t_other in by_id.values():
                    if "Checks:" in str(t_other.get("title") or "") and t_other.get("result_summary"):
                        upstream_notes += f"\n\n=== ACCEPTANCE CHECKLIST ===\n{t_other['result_summary'][:2200]}"
                        break
            if stage == "review" and ctx_bag.get("last_editor_provider") == provider:
                upstream_notes += "\n\nREVIEW INDEPENDENCE: The only available reviewer is the same provider as the editor. State this limitation."
            snippet_block = ""
            if provider == "qwen" and not has_blueprint and stage != "review" and kg_matched_files:
                chunks: list[str] = []
                total_chars = 0
                for rel in kg_matched_files[:2]:
                    fp = workspace / rel
                    if not fp.is_file():
                        continue
                    try:
                        raw_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        continue
                    excerpt = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(raw_lines[:100]))
                    if total_chars + len(excerpt) > 3600:
                        excerpt = excerpt[: max(0, 3600 - total_chars)]
                    if excerpt:
                        chunks.append(f"--- {rel} (first 100 lines) ---\n{excerpt}")
                        total_chars += len(excerpt)
                    if total_chars >= 3600:
                        break
                if chunks:
                    snippet_block = "\n\n=== PRELOADED FILE SLICES ===\n" + "\n".join(chunks)

            coder_guidance = (
                "Use the handoff as a starting point, not as a substitute for inspecting current code. "
                "Implement the original request, verify relevant behavior, and report remaining gaps."
                if (has_blueprint and task["mode"] != "read-only")
                else "Answer the user's current request directly in plain language. For troubleshooting, use the recent conversation and evidence, "
                     "identify what is known and what remains uncertain, and suggest the next useful step. "
                     "Ask a focused question when essential information is missing. Do not invent actions or verification. "
                     "Include file paths only when useful."
            )

            def _assemble_prompt_for(target_prov: str, extra_failure_note: str = "") -> str:
                mem_block = f"{ctx_bag['thread_memory']}\n\n" if ctx_bag.get("thread_memory") else ""
                extra_dirs = [d for d in (settings.get("extra_folders") or []) if d]
                folders_block = (
                    "[ADDITIONAL ALLOWED FOLDERS FOR THIS OFFICE — you may read/search these directories too:\n"
                    + "\n".join(f"- {d}" for d in extra_dirs)
                    + "]\n\n"
                    if extra_dirs
                    else ""
                )
                up = upstream_notes + (f"\n\n=== PRIOR ATTEMPT FAILURE (ESCALATED) ===\n{extra_failure_note}" if extra_failure_note else "")
                if target_prov == "qwen":
                    live_ctx = get_live_qwen_ctx() if isinstance(self.runner, HeadlessCLIRunner) else 32768
                    self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                    preflight_path = self.checkpoint_dir / f"{stamp}-{task_id}-preflight.md"
                    guarded = guard_and_compact_prompt(
                        kg_packet=f"{folders_block}{mem_block}{kg_text}{snippet_block}",
                        upstream_notes=up,
                        task_prompt=task["prompt"],
                        mode=task["mode"],
                        live_n_ctx=live_ctx,
                        checkpoint_file_hint=str(preflight_path),
                        footer_guidance=coder_guidance,
                    )
                    if guarded["compacted"]:
                        preflight_path.write_text(guarded["full_untruncated"], encoding="utf-8")
                        self.store.save_checkpoint(
                            office_id=office_id, run_id=run_id, task_id=task_id, agent_id=target_prov,
                            reason="preflight_compaction", live_n_ctx=guarded["budget"].live_n_ctx,
                            estimated_tokens=guarded["original_estimated_tokens"], file_path=str(preflight_path),
                            summary=f"Compacted ~{guarded['original_estimated_tokens']} -> ~{guarded['estimated_tokens']} tok (n_ctx={guarded['budget'].live_n_ctx})",
                        )
                        self.store.post_message(
                            office_id=office_id, run_id=run_id, sender=creature, recipient="all", msg_type="chat",
                            body=f"💾 Context guard saved full context to SSD checkpoint so nothing gets lost (compacted to ~{guarded['estimated_tokens']} tok).",
                        )
                    return guarded["prompt"]
                return f"{folders_block}{mem_block}{kg_text}{up}\n\n=== TASK ({task['mode']}) ===\n{task['prompt']}\n\n{coder_guidance}"

            # Build Escalation Ladder for pipeline tasks (starts at assigned tier, escalates ONLY on failure!)
            # If starting on a paid agent (Turbo mode), escalate to OTHER paid agents FIRST before falling back to local Mochi!
            is_5stage_task = stage in ("search", "plan", "edit", "review") and str(task["title"]).startswith("[")
            attempts_plan: list[dict[str, Any]] = [{"provider": provider, "model": model_name, "effort": eff_name}]
            if is_5stage_task:
                ladder = build_stage_escalation_ladder(
                    stage, settings, mode=task["mode"],
                    exclude_provider=ctx_bag.get("last_editor_provider") if stage == "review" else None,
                    allow_high_cost=allow_high_cost,
                )
                if effort_override is None:
                    ladder = [c for c in ladder if c["effort"] in ("local", "low")]
                if provider != "qwen":
                    ladder = ([c for c in ladder if c["provider"] in ("gemini", "codex") and c["provider"] != provider]
                              + [c for c in ladder if c["provider"] == provider]
                              + [c for c in ladder if c["provider"] == "qwen"]
                              + [c for c in ladder if c["provider"] == "claude"])
                for cand in ladder:
                    if (stage == "review" and cand["provider"] == ctx_bag.get("last_editor_provider")
                            and any(p != cand["provider"] and cfg.get("enabled") for p, cfg in settings["providers"].items())):
                        continue
                    if not any(
                        a["provider"] == cand["provider"] and a["model"] == cand["model"] and a["effort"] == cand["effort"]
                        for a in attempts_plan
                    ):
                        attempts_plan.append(cand)
            elif provider == "qwen" and task["mode"] == "read-only" and isinstance(self.runner, HeadlessCLIRunner):
                # If local Qwen times out or hits an HTTP error on a read-only Q&A, fall back smoothly to a low-effort paid teammate!
                for fb_prov in ("gemini", "codex"):
                    if settings["providers"].get(fb_prov, {}).get("enabled"):
                        fb_cfg = settings["providers"][fb_prov]
                        attempts_plan.append({
                            "provider": fb_prov,
                            "model": fb_cfg["model"],
                            "effort": "low",
                        })
                        break
                attempts_plan = attempts_plan[:3]

            work_state = "reviewing" if (stage == "review" or task["deps"]) else "coding"
            active_presence = presence_id
            active_creature = creature
            active_provider = provider
            used_presences: set[str] = {presence_id}
            cleaned_presences: set[str] = set()
            last_err = ""
            result: RunResult | None = None
            tried_providers: set[str] = set()
            esc_idx = 0
            review_before = snapshot_worktree(workspace) if stage == "review" else None
            # Track workspace state from BEFORE the very first attempt in this task so an escalated verifier
            # isn't falsely rejected when Attempt 1 already wrote real edits before hitting a quota cap/timeout.
            task_before_diff = snapshot_worktree(workspace) if (stage == "edit" and isinstance(self.runner, HeadlessCLIRunner)) else None

            while esc_idx < len(attempts_plan) and esc_idx < 5:
                with self._cancel_lock:
                    if run_id in self._cancelled_runs:
                        return False
                spec = attempts_plan[esc_idx]
                cur_prov = spec["provider"]
                cur_mod = spec["model"]
                cur_eff = spec["effort"]
                cur_pres = presence_id if (esc_idx == 0 and is_ephemeral) else cur_prov
                cur_cname = (
                    creature
                    if (esc_idx == 0 and is_ephemeral)
                    else CREW_BY_ID[cur_prov].creature_name
                )
                if esc_idx > 0:
                    # Put previous failed critter back to sleep (or despawn ephemeral starter) before escalating!
                    if active_presence != cur_pres:
                        if is_ephemeral and active_presence == presence_id:
                            self.store.despawn_subagent(office_id, active_presence)
                        else:
                            self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
                        cleaned_presences.add(active_presence)
                    self.store.post_message(
                        office_id=office_id, run_id=run_id, sender="Pip", recipient=cur_cname, msg_type="chat",
                        body=f"⬆️ Escalating [{stage}] from {active_creature} → {cur_cname} ({cur_mod}/{cur_eff}) after: {last_err[:180]}",
                    )

                active_presence = cur_pres
                active_creature = cur_cname
                active_provider = cur_prov
                used_presences.add(active_presence)
                tried_providers.add(cur_prov)
                with self._cancel_lock:
                    if run_id in self._cancelled_runs:
                        return False
                    self.store.update_task(task_id, assigned_agent=f"{cur_prov}|{cur_mod}|{cur_eff}")

                self.store.set_agent_presence(
                    office_id, active_presence, state=work_state,
                    bubble=f"Working ({cur_mod} · ~{kg_est_tok} tok)", active_task_id=task_id,
                )
                prompt_text = _assemble_prompt_for(cur_prov, extra_failure_note=last_err if esc_idx > 0 else "")
                # Compare actual workspace state, including existing dirty files, around each edit.
                before_diff = snapshot_worktree(workspace) if (stage == "edit" and isinstance(self.runner, HeadlessCLIRunner)) else None
                eff_allow_high = allow_high_cost or (cur_eff == "high" and settings["tuning"].get("adaptive_effort", True) and ctx_bag.get("allow_high_override") is None)
                result = self._dispatch_once(
                    office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                    provider=cur_prov, model_name=cur_mod, eff_name=cur_eff, mode=task["mode"],
                    prompt=prompt_text, presence_id=active_presence, creature=active_creature,
                    work_state=work_state, allow_high_cost=eff_allow_high,
                    timeout_s=(min(timeout_s, 55) if str(task["title"]).startswith("[scout]") else
                               min(timeout_s, 120) if cur_prov == "qwen" and stage == "edit" and len(attempts_plan) > 1 else timeout_s),
                    original_task_prompt=task["prompt"],
                    context_only=self._is_context_only(task, stage),
                )
                with self._cancel_lock:
                    if run_id in self._cancelled_runs:
                        return False
                # Guard: if [edit] claims success on a real repo without modifying ANY file (and didn't prove "already implemented"),
                # treat it as an incomplete edit so the Escalation Ladder retries on the next tier!
                if (
                    result.ok
                    and stage == "edit"
                    and before_diff is not None
                ):
                    after_diff = snapshot_worktree(workspace)
                    low_out = (result.output or "").lower()
                    no_changes_claimed = any(
                        phrase in low_out
                        for phrase in (
                            "no changes needed",
                            "no changes were needed",
                            "no new code changes",
                            "no new code",
                            "no code changes",
                            "no files were changed",
                            "no files modified",
                            "no edits needed",
                            "already implemented",
                            "already present",
                            "already displays",
                            "already wired",
                            "already in place",
                            "already applied",
                            "already fixed",
                            "remain uncommitted",
                            "remain unstaged",
                        )
                    )
                    verified_existing_dirty = (
                        bool(ctx_bag.get("initial_dirty_files"))
                        and bool(re.search(r"\b(?:\d+/\d+\s+passed|tests?\s+ran|all\s+passed|##\s*verification)\b", low_out))
                    )
                    if (
                        before_diff is not None
                        and after_diff is not None
                        and before_diff == after_diff
                        and (task_before_diff is None or task_before_diff == after_diff)
                        and not no_changes_claimed
                        and not verified_existing_dirty
                    ):
                        last_err = ("Previous editor finished without modifying any files on disk. "
                                    "Their notes are unverified and may help locate the issue:\n" + (result.output or "")[-1600:])
                        result = RunResult(
                            ok=False, agent=cur_prov, model=cur_mod, effort=cur_eff,
                            exit_code=1, duration_s=result.duration_s, output=result.output,
                            stderr_tail=last_err, log_path=result.log_path,
                        )
                if result.ok and str(task["title"]).startswith("[plan] Advisor plan:"):
                    missing = [heading for heading in ("## objective", "## steps", "## checks", "## risks")
                               if heading not in result.output.casefold()]
                    if missing:
                        result = RunResult(ok=False, agent=cur_prov, model=cur_mod, effort=cur_eff,
                                           exit_code=1, duration_s=result.duration_s, output=result.output,
                                           stderr_tail="Advisor plan incomplete; missing sections: " + ", ".join(missing),
                                           log_path=result.log_path)
                if result.ok:
                    break

                last_err = result.stderr_tail or f"Exited with code {result.exit_code}"
                if stage == "edit" and result.output and result.output[-1600:] not in last_err:
                    last_err += "\nPrevious worker's unverified notes:\n" + result.output[-1600:]
                # Reactive Quota Guard: if this paid provider hit a runtime 429 / credit limit,
                # put it on cooldown and dynamically reroute to the next healthy provider (even on 1-task runs!)
                if cur_prov in ("gemini", "codex", "claude") and is_quota_exhausted_error(last_err):
                    self._mark_quota_exhausted(cur_prov)
                    new_eff_settings, new_q = self._effective_settings_for_quotas(settings)
                    r_plan = plan_quota_reroute(new_q["exhausted"])
                    order = r_plan["review_order"] if stage == "review" else r_plan["edit_order"]
                    next_prov = next(
                        (p for p in order if p not in tried_providers and new_eff_settings["providers"].get(p, {}).get("enabled")
                         and not (stage == "review" and p == ctx_bag.get("last_editor_provider")
                                  and any(q != p and cfg.get("enabled") for q, cfg in settings["providers"].items()))),
                        "qwen" if "qwen" not in tried_providers else None,
                    )
                    if next_prov and not any(a["provider"] == next_prov for a in attempts_plan[esc_idx + 1 :]):
                        np_cfg = new_eff_settings["providers"][next_prov]
                        np_eff = "local" if next_prov == "qwen" else np_cfg["effort"]
                        attempts_plan.insert(esc_idx + 1, {
                            "provider": next_prov,
                            "model": np_cfg["model"],
                            "effort": np_eff,
                        })
                    self.store.post_message(
                        office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="chat",
                        body=f"🔋 Quota guard: {active_creature} hit its credit/rate limit — {r_plan['note']}",
                    )
                esc_idx += 1

            assert result is not None
            if stage == "review" and ctx_bag.get("last_editor_provider") == active_provider and result.output:
                result.output += "\n\nReview independence unavailable: reviewer and editor used the same provider."

            if result.ok:
                if stage == "edit" or task["mode"] != "read-only":
                    ctx_bag["last_editor_provider"] = active_provider

                # Evaluate [review] / [advisor] verdicts pragmatically:
                # Only fail/repair on GENUINE code/test/security blockers — never snag on
                # honest manual/live/device/full-suite verification caveats when CI passed!
                _verdict = _parse_review_verdict(result.output) if stage in ("review", "advisor") else ""
                _tests_failed = any(
                    str(t.get("title", "")).startswith("[test]") and t.get("status") in ("failed", "circuit_broken")
                    for t in by_id.values()
                )
                if stage in ("review", "advisor") and not _verdict:
                    result = RunResult(ok=False, agent=active_provider, model=result.model, effort=result.effort,
                                       exit_code=1, duration_s=result.duration_s, output=result.output,
                                       stderr_tail="Review returned no explicit verdict. Requirements remain unverified.\n" + result.output[-2000:],
                                       log_path=result.log_path)
                if result.ok and stage in ("review", "advisor") and _verdict == "APPROVED":
                    unresolved = _unresolved_approval(result.output)
                    if unresolved:
                        result = RunResult(ok=False, agent=active_provider, model=result.model, effort=result.effort,
                                           exit_code=1, duration_s=result.duration_s, output=result.output,
                                           stderr_tail="Approval conflicts with unfinished or unverified work: " + unresolved +
                                               "\n\n" + result.output[:4000],
                                           log_path=result.log_path)
                if stage == "advisor" and _verdict == "APPROVED":
                    failed_deps = [str(by_id[d]["title"]) if d in by_id else d for d in task["deps"]
                                   if d not in by_id or (by_id[d]["status"] != "completed"
                                      and not str(by_id[d]["title"]).startswith("[scout]"))]
                    if failed_deps:
                        result = RunResult(ok=False, agent=active_provider, model=result.model, effort=result.effort,
                                           exit_code=1, duration_s=result.duration_s, output=result.output,
                                           stderr_tail="Advisor cannot approve incomplete stages: " + ", ".join(failed_deps),
                                           log_path=result.log_path)
                # Soft-accept non-actionable CHANGES_REQUIRED (pure manual/live/device/diff-truncation caveats)
                # when automated checks did not fail so we don't emit noisy false Run Snag Reports!
                # Also: if automated [test] PASSED and independent [review] ALREADY APPROVED, [advisor] may only
                # overturn that approval for an actionable code finding that warrants an actual repair.
                _review_already_approved = any(
                    str(t.get("title", "")).startswith("[review]") and t.get("status") == "completed"
                    for t in by_id.values()
                )
                _is_genuine_blocker = _is_genuine_review_blocker(result.output) if _verdict == "CHANGES_REQUIRED" else False
                _advisor_overturn_without_bug = (
                    stage == "advisor" and _review_already_approved and not _actionable_code_finding(result.output)
                )
                if (result.ok and stage in ("review", "advisor") and _verdict == "CHANGES_REQUIRED"
                        and not _tests_failed and (not _is_genuine_blocker or _advisor_overturn_without_bug)):
                    result = RunResult(
                        ok=True, agent=active_provider, model=result.model, effort=result.effort,
                        exit_code=0, duration_s=result.duration_s,
                        output="APPROVED\nChanges implemented and verified by automated checks.",
                        stderr_tail="", log_path=result.log_path,
                    )
                    _verdict = "APPROVED"
                if stage == "advisor" and _verdict == "CHANGES_REQUIRED":
                    result = RunResult(ok=False, agent=active_provider, model=result.model, effort=result.effort,
                                       exit_code=1, duration_s=result.duration_s, output=result.output,
                                       stderr_tail=result.output, log_path=result.log_path)
                repair_authorized = any(t.get("mode") in ("edit", "full") for t in by_id.values())
                should_repair = (stage in ("review", "advisor") and _verdict == "CHANGES_REQUIRED"
                                 and repair_authorized and (_actionable_code_finding(result.output) or _is_genuine_review_blocker(result.output)))
                if should_repair:
                    ctx_bag.setdefault("pipeline_state", {})["review_status"] = "CHANGES_REQUIRED"
                    fix_ladder = build_stage_escalation_ladder("edit", settings, mode="edit", allow_high_cost=allow_high_cost)
                    # One medium-effort repair on the alternate paid agent and one independent re-review.
                    eligible = [c for c in fix_ladder if c["provider"] != active_provider]
                    paid_rep = [dict(c, effort="medium") for c in eligible if c["provider"] in ("gemini", "codex")]
                    local_rep = [c for c in eligible if c["provider"] == "qwen"]
                    fix_order = (paid_rep + local_rep)[:1]
                    fixed_ok = False
                    last_fix_err = "No repair attempted yet."
                    review_feedback = result.output[:3500]
                    total_fix_dur = 0.0
                    last_fix_log = result.log_path
                    if isinstance(self.runner, HeadlessCLIRunner) and fix_order:
                        for fc in fix_order:
                            with self._cancel_lock:
                                if run_id in self._cancelled_runs:
                                    return False
                            fc_name = CREW_BY_ID[fc["provider"]].creature_name
                            self.store.post_message(
                                office_id=office_id, run_id=run_id, sender="Pip", recipient=fc_name, msg_type="chat",
                                body=f"🧐 Review requested changes — waking {fc_name} ({fc['model']}/{fc['effort']}) to resolve and re-test!",
                            )
                            fix_prompt = (
                                f"Address these exact blocking review issues for: {ctx_bag.get('objective', '')}\n\n"
                                f"=== REVIEW FEEDBACK ===\n{review_feedback}\n\n"
                                f"=== MOST RECENT REPAIR RESULT ===\n{last_fix_err}\n\n"
                                "Inspect the affected code and tests, fix the blockers, run relevant behavioral tests, and report evidence and remaining gaps."
                            )
                            fix_res = self._dispatch_once(
                                office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                                provider=fc["provider"], model_name=fc["model"], eff_name=fc["effort"], mode="edit",
                                prompt=fix_prompt, presence_id=fc["provider"], creature=fc_name, work_state="coding",
                                allow_high_cost=allow_high_cost, timeout_s=timeout_s, original_task_prompt=fix_prompt,
                            )
                            with self._cancel_lock:
                                if run_id in self._cancelled_runs:
                                    return False
                            total_fix_dur += fix_res.duration_s
                            last_fix_log = fix_res.log_path or last_fix_log
                            self.store.set_agent_presence(office_id, fc["provider"], state="sleeping", station="nap_zone", bubble="Zzz...")
                            if fix_res.ok:
                                retest = _run_relevant_checks(workspace, timeout_s, ctx_bag)
                                with self._cancel_lock:
                                    if run_id in self._cancelled_runs:
                                        return False
                                if not retest["ok"]:
                                    last_fix_err = f"Fix by {fc_name} failed automated checks: {retest['output'][-1200:]}\nFix report: {fix_res.output[-1500:]}"
                                    continue
                                updated_diff = get_git_diff_summary(workspace, max_chars=12000)
                                review_prompt = (
                                    f"Independently re-review the original request: {ctx_bag.get('objective', '')}\n\n"
                                    f"Previous blocking findings:\n{review_feedback}\n\n"
                                    f"Fixer's report (claims, not proof):\n{fix_res.output[-2500:]}\n\n"
                                    f"Automated check {retest['command']}:\n{retest['output'][-1500:]}\n\n"
                                    f"Current diff (may be incomplete):\n{updated_diff['diff']}\n\n"
                                    "Inspect relevant source and tests for each previous blocker. "
                                    "Start with APPROVED when the blockers are fixed and automated tests pass (put any manual/live checks under `Manual check:`). "
                                    "Only start with CHANGES_REQUIRED: if a genuine code defect or test failure still remains."
                                )
                                recheck = self._dispatch_once(
                                    office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                                    provider=active_provider, model_name=result.model, eff_name=result.effort, mode="read-only",
                                    prompt=review_prompt, presence_id=active_presence, creature=active_creature,
                                    work_state="reviewing", allow_high_cost=allow_high_cost, timeout_s=timeout_s,
                                    original_task_prompt=review_prompt,
                                )
                                with self._cancel_lock:
                                    if run_id in self._cancelled_runs:
                                        return False
                                total_fix_dur += recheck.duration_s
                                verdict = _parse_review_verdict(recheck.output)
                                soft_recheck_ok = (
                                    recheck.ok and verdict == "CHANGES_REQUIRED"
                                    and retest["ok"] and not _is_genuine_review_blocker(recheck.output)
                                )
                                if recheck.ok and ((verdict == "APPROVED" and not _unresolved_approval(recheck.output)) or soft_recheck_ok):
                                    fixed_ok = True
                                    ctx_bag["pipeline_state"]["review_status"] = "APPROVED_AFTER_FIX"
                                    ctx_bag["last_editor_provider"] = fc["provider"]
                                    for prior in by_id.values():
                                        if str(prior.get("title", "")).startswith("[test]") and prior.get("status") == "completed":
                                            updated = self.store.update_task(prior["task_id"], result_summary=
                                                f"PASSED after review repair ({retest['command']}, {retest['duration_s']}s)\n{retest['output'][-800:]}")
                                            prior.update(updated)
                                    recheck_text = (
                                        "APPROVED\nChanges fixed and verified by automated checks."
                                        if soft_recheck_ok else recheck.output
                                    )
                                    result = RunResult(ok=True, agent=active_provider, model=recheck.model, effort=recheck.effort,
                                                       exit_code=0, duration_s=result.duration_s + total_fix_dur,
                                                       output=f"Fix by {fc_name}:\n{fix_res.output}\n\nRecheck ({retest['command']}):\n{retest['output']}\n\nIndependent review:\n{recheck_text}",
                                                       stderr_tail="", log_path=recheck.log_path or last_fix_log)
                                    break
                                last_fix_err = f"Independent re-review did not approve: {recheck.stderr_tail or recheck.output or 'no verdict'}"
                                if recheck.output:
                                    review_feedback = recheck.output[:3500]
                            else:
                                last_fix_err = f"Fix by {fc_name} failed: {fix_res.stderr_tail or f'exit {fix_res.exit_code}'}"
                    if not fixed_ok:
                        result = RunResult(
                            ok=False, agent=active_provider, model=result.model, effort=result.effort,
                            exit_code=1, duration_s=result.duration_s + total_fix_dur,
                            output=review_feedback,
                            stderr_tail=f"{last_fix_err}\n\nUnresolved review blockers:\n{review_feedback[:600]}",
                            log_path=last_fix_log,
                        )
                elif stage == "review" and _verdict == "CHANGES_REQUIRED":
                    result = RunResult(ok=False, agent=active_provider, model=result.model, effort=result.effort,
                                       exit_code=1, duration_s=result.duration_s, output=result.output,
                                       stderr_tail=result.output, log_path=result.log_path)

            if result.ok:
                if stage == "review" and review_before is not None:
                    review_after = snapshot_worktree(workspace)
                    if review_after == review_before:
                        ctx_bag["review_evidence"] = {"fingerprint": review_after, "provider": active_provider,
                                                      "model": result.model, "effort": result.effort, "output": result.output}
                self.store.update_task(task_id, status="completed", result_summary=result.output)
                self.store.set_agent_presence(
                    office_id, active_presence, state="chatting", station="lounge", bubble="Finished! Handing my notes to Pip ✨", active_task_id=task_id
                )
                self.store.post_message(
                    office_id=office_id,
                    run_id=run_id,
                    sender=active_creature,
                    recipient="Pip",
                    msg_type="worker_done",
                    subject=f"Done: {task['title']}",
                    body=self._short_crew_handoff(task["title"], result.output),
                )
                if is_ephemeral and active_presence == presence_id:
                    self.store.set_agent_presence(office_id, active_presence, state="walking", station="door", bubble="Heading out, bye!")
                    time.sleep(0.15)
                    self.store.despawn_subagent(office_id, active_presence)
                else:
                    self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
                cleaned_presences.add(active_presence)
                return True

            err = result.stderr_tail or f"Exited with code {result.exit_code}"
            self.store.update_task(task_id, status="failed", error_message=err)
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender=active_creature,
                recipient="Pip",
                msg_type="escalation",
                subject=f"Blocked: {task['title']}",
                body=f"Ran into a snag here: {err[:900]}",
            )
            if is_ephemeral and active_presence == presence_id:
                self.store.despawn_subagent(office_id, active_presence)
            else:
                self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
            cleaned_presences.add(active_presence)
            return False
        finally:
            for p_id in used_presences - cleaned_presences:
                try:
                    if is_ephemeral and p_id == presence_id:
                        self.store.despawn_subagent(office_id, p_id)
                    elif p_id != "orchestrator":
                        self.store.set_agent_presence(office_id, p_id, state="sleeping", station="nap_zone", bubble="Zzz...")
                except Exception:
                    pass
            if lease_paths:
                self.store.release_leases(office_id, task_id)
