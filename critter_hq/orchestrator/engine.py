"""Pip the Owl — Deterministic & LLM-plannable DAG orchestrator with per-task model/effort routing, dynamic critters, and warm groupchat."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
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
    classify_task_complexity,
    classify_task_type,
    evaluate_provider_quotas,
    is_bug_diagnosis_question,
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
    get_live_qwen_ctx,
    resolve_qwen_api_key,
    run_deterministic_test_stage,
)
from critter_hq.runners.git_vcs import auto_commit_and_push, create_pre_edit_checkpoint
from critter_hq.runners.qwen_native import (
    classify_complexity_with_qwen,
    compress_log_with_qwen,
    split_parallel_subtasks_with_qwen,
    synthesize_pip_report,
)
from critter_hq.store.db import CritterStore


class OfficeOrchestrator:
    """Coordinates permanent crew and dynamically spawned sub-agent critters inside an Office."""

    def __init__(
        self,
        store: CritterStore,
        runner: AgentRunner | None = None,
        log_dir: Path | None = None,
        quota_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.store = store
        self.runner: AgentRunner = runner or HeadlessCLIRunner()
        self.log_dir = log_dir or (store.db_path.parent / "logs")
        self.checkpoint_dir = store.db_path.parent / "checkpoints"
        self._quota_provider = quota_provider
        self._quota_lock = threading.Lock()
        self._quota_cooldowns: dict[str, float] = {}
        self._bg_threads: list[threading.Thread] = []
        self._cancel_lock = threading.Lock()
        self._cancel_events: dict[str, list[threading.Event]] = {}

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
        """Immediately & safely halt all active agents, pending tasks, and leases in ONLY this office."""
        with self._cancel_lock:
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
            self.store.conn.execute("DELETE FROM file_leases WHERE office_id = ?", (office_id,))
            self.store.conn.commit()

        # Despawn ephemeral subagents and return permanent crew in THIS office to sleep cleanly
        for p in self.store.get_office_presence(office_id):
            aid = p["agent_id"]
            if p.get("profile", {}).get("is_ephemeral"):
                self.store.despawn_subagent(office_id, aid)
            elif aid == "orchestrator":
                self.store.set_agent_presence(office_id, aid, state="sleeping", station="boss_desk", bubble="Stopped cleanly — ready when you are!")
            elif p["state"] != "sleeping":
                self.store.set_agent_presence(office_id, aid, state="sleeping", station="nap_zone", bubble="Zzz...")

        stopped_cnt = max(len(events), cancelled_tasks)
        if stopped_cnt:
            self.store.post_message(
                office_id=office_id,
                sender="Pip",
                recipient="Boss",
                msg_type="chat",
                body=f"🛑 Stopped this office cleanly ({len(events)} live process(es) signalled, {cancelled_tasks} task(s) cancelled, file leases released). Other offices & Qwen untouched!",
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
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Deterministically plan a Run + Task DAG strictly honoring disabled agents & per-task model/effort policy."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        raw_settings = office["settings"]
        settings, quota_status = self._effective_settings_for_quotas(raw_settings)
        strategy_key = strategy.strip().lower()
        orch_mode = office.get("orchestrator_mode") or "deterministic"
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

        if strategy_key == "auto" and orch_mode in ("llm-qwen", "llm-gemini", "llm-terra", "llm-luna"):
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

        def _review_prompt(obj: str) -> str:
            return (
                "STAGE 5 [review] — Independent diff-only verification. Do NOT edit files.\n"
                "Inspect the GIT DIFF and AUTOMATED TEST RESULT below against the Boss objective & acceptance criteria.\n"
                "Verify strictly:\n"
                "1. Every requirement in the Boss objective is genuinely wired end-to-end (backend + API + UI where applicable).\n"
                "2. No invented/unverified model IDs, config keys, or broken references were introduced.\n"
                "3. Only flag `CHANGES_REQUIRED:` for real functional bugs, wrong IDs, missing requirements, security issues, or failing tests — NOT style/docstring nitpicks.\n"
                "Start your very first line with EITHER:\n"
                "- `APPROVED` — if all requirements are met cleanly with no regressions, followed by 2–3 concise bullets; OR\n"
                "- `CHANGES_REQUIRED:` — followed by exact concrete blocking defects and exact file/line fixes needed.\n\n"
                f"BOSS OBJECTIVE: {obj}"
            )

        def _resolve_complexity(obj: str) -> str:
            """Use fast local Qwen (0 API cost) when online, falling back seamlessly to 0-token heuristic."""
            if isinstance(self.runner, HeadlessCLIRunner) and settings["providers"]["qwen"]["enabled"]:
                q_cls = classify_complexity_with_qwen(obj, api_key=resolve_qwen_api_key())
                if q_cls in ("simple", "moderate", "complex"):
                    return q_cls
            return classify_task_complexity(obj)

        def _build_5stage_dag(obj: str, edit_mode: str) -> list[dict[str, Any]]:
            """Build the optimal 5-Stage Escalating Multi-Agent DAG:
            Wave 1 (Parallel!): [search] (Mochi local) + [plan] (Nova/Bolt low) + [plan:checks] (Bolt/Nova low when all 3 enabled)
            Wave 2: [edit] (Tier 1 Mochi -> automatic escalation ladder on failure!)
            Wave 3: [test] (Tier 0 Pip deterministic test runner, 0 LLM tokens -> auto fail/escalate/fix/retest!)
            Wave 4: [review] (Independent diff-only verifier -> auto fix loop if CHANGES_REQUIRED!)
            """
            search_ladder = build_stage_escalation_ladder("search", settings, mode="read-only", allow_high_cost=allow_high_cost)
            plan_ladder = build_stage_escalation_ladder("plan", settings, mode=edit_mode, allow_high_cost=allow_high_cost)
            edit_ladder = build_stage_escalation_ladder("edit", settings, mode=edit_mode, allow_high_cost=allow_high_cost)
            if not edit_ladder:
                raise ValueError("All agents are disabled in this office. Enable at least one in the Pip tab.")

            dag: list[dict[str, Any]] = []
            wave1_ids: list[str] = []
            used_wave1_provs: set[str] = set()

            # 1a. High-token Search Scout on free local GPU (Mochi) when qwen is enabled
            if search_ladder and search_ladder[0]["provider"] == "qwen":
                s_route = search_ladder[0]
                t_search = make_task(f"[search] {obj[:56]}", _search_prompt(obj), s_route, "read-only")
                dag.append(t_search)
                wave1_ids.append(t_search["task_id"])
                used_wave1_provs.add("qwen")

            # 1b. Implementation Blueprint Planner (lowest enabled paid tier, runs IN PARALLEL with Mochi search!)
            complexity = _resolve_complexity(obj)
            plan_paid = [c for c in plan_ladder if c["provider"] != "qwen"]
            if plan_paid:
                p1 = dict(plan_paid[0])
                if not effort:
                    p1["effort"] = select_adaptive_effort(
                        p1["provider"], "plan", complexity, settings, allow_high_cost=allow_high_cost
                    )
                t_plan = make_task(f"[plan] {obj[:56]}", _blueprint_prompt(obj), p1, "read-only")
                dag.append(t_plan)
                wave1_ids.append(t_plan["task_id"])
                used_wave1_provs.add(p1["provider"])

                # 1c. When ALL 3 agents are enabled, wake the 3rd critter IN PARALLEL for Acceptance & Risk Checks!
                p2_list = [c for c in plan_paid if c["provider"] not in used_wave1_provs]
                if p2_list:
                    p2 = dict(p2_list[0])
                    if not effort:
                        p2["effort"] = select_adaptive_effort(
                            p2["provider"], "review", complexity, settings, allow_high_cost=allow_high_cost
                        )
                    t_chk = make_task(f"[plan] Checks: {obj[:48]}", _acceptance_prompt(obj), p2, "read-only")
                    dag.append(t_chk)
                    wave1_ids.append(t_chk["task_id"])
                    used_wave1_provs.add(p2["provider"])
            elif not wave1_ids:
                # Fallback if only one non-qwen provider is enabled
                p_only = dict(plan_ladder[0])
                if not effort:
                    p_only["effort"] = select_adaptive_effort(
                        p_only["provider"], "plan", complexity, settings, allow_high_cost=allow_high_cost
                    )
                t_plan = make_task(f"[plan] {obj[:56]}", _blueprint_prompt(obj), p_only, "read-only")
                dag.append(t_plan)
                wave1_ids.append(t_plan["task_id"])

            # 2. Edit Stage: starts at lowest functional tier (Tier 1 Mochi if enabled), escalates automatically on failure!
            e_route = edit_ladder[0]
            t_edit = make_task(
                f"[edit] {obj[:56]}",
                f"STAGE 3 [edit] — Execute the exact Implementation Blueprint & Verbatim Context from your teammates to complete: {obj}",
                e_route,
                edit_mode,
                deps=wave1_ids,
            )
            dag.append(t_edit)

            # 3. Test Stage: Tier 0 deterministic zero-LLM-token automated test runner (with auto-escalating fix loop!)
            t_test = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"[test] Automated verification [0-tok CI]",
                prompt=f"STAGE 4 [test] — Run automated test suite & verify zero regressions for: {obj}",
                assigned_agent="orchestrator|deterministic-ci|zero-token",
                mode="read-only",
                deps=[t_edit["task_id"]],
                lease_paths=[],
            )
            dag.append(t_test)

            # 4. Review Stage: Independent diff-only verification (picks a different provider family from editor!)
            rev_ladder = build_stage_escalation_ladder(
                "review", settings, mode="read-only", exclude_provider=e_route["provider"], allow_high_cost=allow_high_cost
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
                _review_prompt(obj),
                r_route,
                "read-only",
                deps=[t_test["task_id"]],
            )
            dag.append(t_rev)
            return dag

        def _build_turbo_edit_dag(obj: str, edit_mode: str) -> list[dict[str, Any]]:
            """Fast paid-first pipeline with automatic complexity-based model/effort AND parallel multi-agent teamwork for large tasks."""
            complexity = _resolve_complexity(obj)
            edit_ladder = build_stage_escalation_ladder("edit", settings, mode=edit_mode, allow_high_cost=allow_high_cost)
            # Prefer cheapest + fastest paid agent: Nova (gemini) first, then Bolt (codex), keeping Claude in reserve!
            gem_paid = [c for c in edit_ladder if c["provider"] == "gemini"]
            codex_paid = [c for c in edit_ladder if c["provider"] == "codex"]
            claude_res = [c for c in edit_ladder if c["provider"] == "claude"]
            ordered_paid = gem_paid + codex_paid + claude_res
            e_route = dict(ordered_paid[0] if ordered_paid else edit_ladder[0])
            if not model:
                e_route["model"] = select_adaptive_model(e_route["provider"], "edit", complexity, settings)
            if not effort:
                e_route["effort"] = select_adaptive_effort(
                    e_route["provider"], "edit", complexity, settings, allow_high_cost=allow_high_cost
                )
                # Guard: gemini-4-hydrogen on 'high' consistently times out at 180s in headless mode; helium/neon handle it cleanly
                if e_route["provider"] == "gemini" and e_route["model"] == "gemini-4-hydrogen" and e_route["effort"] == "high":
                    e_route["effort"] = "medium"

            # Parallel Multi-Agent Teamwork: for complex multi-part tasks when >= 2 paid agents (Nova + Bolt) are enabled,
            # ask free local Qwen if the work cleanly splits into 2 disjoint non-overlapping file/area streams!
            parallel_splits: list[dict[str, Any]] | None = None
            second_paid = next((c for c in ordered_paid if c["provider"] != e_route["provider"] and c["provider"] != "claude"), None)
            if (
                complexity == "complex"
                and second_paid is not None
                and isinstance(self.runner, HeadlessCLIRunner)
                and settings["providers"]["qwen"]["enabled"]
            ):
                kg_hint = build_context_packet(self.store, office_id, obj, max_chars=1200)["packet"]
                parallel_splits = split_parallel_subtasks_with_qwen(
                    objective=obj, kg_summary=kg_hint, api_key=resolve_qwen_api_key()
                )

            if parallel_splits and second_paid is not None:
                s1, s2 = parallel_splits[0], parallel_splits[1]
                r2 = dict(second_paid)
                if not model:
                    r2["model"] = select_adaptive_model(r2["provider"], "edit", complexity, settings)
                if not effort:
                    r2["effort"] = select_adaptive_effort(
                        r2["provider"], "edit", complexity, settings, allow_high_cost=allow_high_cost
                    )
                c1_name = CREW_BY_ID[e_route["provider"]].creature_name
                c2_name = CREW_BY_ID[r2["provider"]].creature_name
                t_e1 = make_task(
                    f"[edit] {s1['title'][:52]}",
                    (
                        f"STAGE 1A [parallel edit] — You are working IN PARALLEL with teammate {c2_name} (who owns: {s2['scope'] or s2['title']}).\n"
                        f"YOUR ASSIGNED SCOPE (edit ONLY these files/areas so you never conflict): {s1['scope'] or s1['title']}\n\n"
                        f"SUBTASK: {s1['prompt']}\n\n"
                        "Apply surgical edits immediately. Do NOT touch your teammate's files or run slow full test suites."
                    ),
                    e_route,
                    edit_mode,
                )
                t_e2 = make_task(
                    f"[edit] {s2['title'][:52]}",
                    (
                        f"STAGE 1B [parallel edit] — You are working IN PARALLEL with teammate {c1_name} (who owns: {s1['scope'] or s1['title']}).\n"
                        f"YOUR ASSIGNED SCOPE (edit ONLY these files/areas so you never conflict): {s2['scope'] or s2['title']}\n\n"
                        f"SUBTASK: {s2['prompt']}\n\n"
                        "Apply surgical edits immediately. Do NOT touch your teammate's files or run slow full test suites."
                    ),
                    r2,
                    edit_mode,
                )
                edit_ids = [t_e1["task_id"], t_e2["task_id"]]
                edit_tasks = [t_e1, t_e2]
            else:
                t_edit = make_task(
                    f"[edit] {obj[:56]}",
                    (
                        f"STAGE 1 [edit] — Using the preloaded Knowledge Graph file slices below, apply the exact, "
                        f"minimal, surgical edits needed to complete: {obj}\n"
                        "Spend at most 3-4 quick targeted reads, then apply edits immediately. "
                        "Do NOT scan unrelated directories or run slow full test suites (the automated [test] stage runs next). "
                        "Reply concisely with the exact files changed and why."
                    ),
                    e_route,
                    edit_mode,
                )
                edit_ids = [t_edit["task_id"]]
                edit_tasks = [t_edit]

            t_test = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title="[test] Automated verification [0-tok CI]",
                prompt=f"STAGE 2 [test] — Run fast targeted tests & verify zero regressions for: {obj}",
                assigned_agent="orchestrator|deterministic-ci|zero-token",
                mode="read-only",
                deps=edit_ids,
                lease_paths=[],
            )
            rev_ladder = build_stage_escalation_ladder(
                "review", settings, mode="read-only", exclude_provider=e_route["provider"], allow_high_cost=allow_high_cost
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
                _review_prompt(obj),
                r_route,
                "read-only",
                deps=[t_test["task_id"]],
            )
            return [*edit_tasks, t_test, t_rev]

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

        tasks = []
        if strategy_key == "5-stage":
            tasks.extend(_build_5stage_dag(objective, "edit" if mode == "read-only" else mode))

        elif strategy_key == "auto":
            primary = resolve_route(
                settings,
                task_type=inferred_type,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            # Smart Q&A shortcut: if Boss asks a pure question ("tell me the command to run jarvis"),
            # answer quickly in read-only mode even if the UI dropdown was left on Edit!
            # Route real bug/UI/performance diagnoses to Nova (low effort, fast & accurate) instead of 4B Mochi.
            if mode != "read-only" and is_read_only_question(objective):
                qa_route = primary
                needs_vision_or_diag = is_bug_diagnosis_question(objective) or ("[Attached image:" in objective)
                if needs_vision_or_diag and primary["provider"] == "qwen" and settings["providers"]["gemini"]["enabled"]:
                    qa_route = resolve_route(
                        settings,
                        task_type="analysis",
                        explicit_provider="gemini",
                        effort_override="low",
                        allow_high_cost=allow_high_cost,
                    )
                tasks.append(make_task(objective[:72], objective, qa_route, "read-only"))
            # Fast Paid-First Turbo Pipeline for real EDIT tasks (skips slow 2-min local search/plan waves!)
            elif mode != "read-only":
                tasks.extend(_build_turbo_edit_dag(objective, mode))
            elif inferred_type == "review":
                # Do a free local pass if qwen is enabled and different from reviewer, then review!
                if settings["providers"]["qwen"]["enabled"] and primary["provider"] != "qwen":
                    first = resolve_route(settings, task_type="analysis", explicit_provider="qwen")
                    t1 = make_task(f"First look: {objective[:52]}", objective, first, mode)
                    t2 = make_task(
                        f"Review: {objective[:52]}",
                        f"Review the primary findings for accuracy, edge cases, and missing evidence on: {objective}",
                        primary,
                        "read-only",
                        deps=[t1["task_id"]],
                    )
                    tasks.extend([t1, t2])
                else:
                    tasks.append(make_task(objective[:72], objective, primary, mode))
            else:
                tasks.append(make_task(objective[:72], objective, primary, mode))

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
        )
        use_subagents = spawn_as_subagents or strategy.strip().lower() == "spawn-subagents"
        t = threading.Thread(
            target=self.execute_run,
            kwargs={
                "office_id": office_id,
                "run_id": run["run_id"],
                "allow_high_cost": allow_high_cost,
                "timeout_s": eff_timeout,
                "spawn_as_subagents": use_subagents,
                "callback_url": callback_url,
                "callback_token": callback_token,
            },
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

    def execute_run(
        self,
        *,
        office_id: str,
        run_id: str,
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
        thread_memory = self.store.build_thread_memory(office_id, thread_id, max_chars=750, exclude_run_id=run_id)
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            thread_id=thread_id,
            sender="Boss",
            recipient="Pip",
            msg_type="boss",
            subject="Directive",
            body=objective_text,
        )

        index_office_workspace(self.store, office_id, workspace)
        # Compact shared PipelineState + lightweight per-group-chat memory (~185 tok max)
        run_context: dict[str, Any] = {
            "objective": objective_text,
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
        }

        all_succeeded = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="critter-worker") as pool:
            while True:
                tasks = self.store.list_tasks(office_id, run_id=run_id)
                by_id = {t["task_id"]: t for t in tasks}

                ready_batch: list[dict[str, Any]] = []
                for task in tasks:
                    if task["status"] == "pending":
                        dep_objs = [by_id[d] for d in task["deps"] if d in by_id]
                        dep_statuses = [d["status"] for d in dep_objs]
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
                        elif any(s in ("failed", "circuit_broken") for s in dep_statuses):
                            self.store.update_task(
                                task["task_id"], status="failed", error_message="Blocked because upstream dependency failed."
                            )
                            all_succeeded = False
                        elif all(s == "completed" for s in dep_statuses):
                            task = self.store.update_task(task["task_id"], status="ready")
                            ready_batch.append(task)
                    elif task["status"] == "ready":
                        ready_batch.append(task)

                if not ready_batch:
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

                futures = [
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
                    for task, presence_id, is_ephemeral in wave_assignments
                ]
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        if not fut.result():
                            all_succeeded = False
                    except Exception as exc:
                        all_succeeded = False
                        self.store.post_message(
                            office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss",
                            msg_type="escalation", body=f"Worker hit an unexpected error: {exc}",
                        )

        final_status = "completed" if all_succeeded else "failed"
        self.store.update_run_status(run_id, office_id, final_status)
        done_tasks = self.store.list_tasks(office_id, run_id=run_id)
        vcs_note = ""
        vcs_detail = ""
        extra_note = ""

        if all_succeeded:
            had_edit = any(t.get("mode") != "read-only" for t in done_tasks)
            if had_edit and isinstance(self.runner, HeadlessCLIRunner):
                auto_push = bool(settings["tuning"].get("auto_git_push", True))
                vcs = auto_commit_and_push(workspace, objective_text, run_id, push=auto_push)
                if vcs.get("committed"):
                    skip_cnt = len(vcs.get("skipped") or [])
                    skip_txt = f", skipped {skip_cnt} cache/memory file(s)" if skip_cnt else ""
                    if vcs.get("pushed"):
                        extra_git = ""
                        if vcs.get("rebased"):
                            extra_git = " (auto-rebased onto latest remote)"
                        elif vcs.get("backup_branch"):
                            extra_git = f" (conflict-safe backup branch `{vcs['backup_branch']}`)"
                        vcs_detail = (
                            f"Saved and backed up to GitHub (`{vcs['branch']}`{extra_git}, "
                            f"{len(vcs['files'])} file(s){skip_txt}, commit `{vcs['sha']}`). Undo anytime: `{vcs['rollback_cmd']}`"
                        )
                    elif vcs.get("push_error"):
                        vcs_detail = (
                            f"Saved locally ({len(vcs['files'])} file(s){skip_txt}, commit `{vcs['sha']}`), "
                            f"but uploading to GitHub failed: {vcs['push_error'][:160]}"
                        )
                    else:
                        vcs_detail = (
                            f"Saved locally ({len(vcs['files'])} file(s){skip_txt}, commit `{vcs['sha']}`). "
                            f"Undo anytime: `{vcs['rollback_cmd']}`"
                        )
                    vcs_note = f" [commit {vcs['sha']}]"

            self.store.add_milestone(
                office_id,
                f"Completed: {objective_text[:80]}{vcs_note}",
                kind="milestone",
                status="done",
                details=f"Run {run_id} finished {len(done_tasks)} task(s) for: {objective_text}",
            )
            diff_after = get_git_diff_summary(workspace, max_chars=400)
            changed_py = [f for f in diff_after.get("changed_files", []) if f.startswith("critter_hq/") and f.endswith(".py")]
            if changed_py:
                extra_note = (
                    f"The backend server code changed ({len(changed_py)} file(s)) — "
                    "restart CritterHQ so the new updates take effect live."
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
        """Synthesize crew handoffs into a clean, human-readable Markdown report from Pip."""
        crew_reports: list[dict[str, str]] = []
        for t in tasks:
            prov = normalize_agent(str(t.get("assigned_agent") or "qwen").split("|")[0])
            cname = CREW_BY_ID[prov].creature_name if prov in CREW_BY_ID else prov
            crew_reports.append({
                "agent": cname,
                "title": str(t.get("title") or ""),
                "status": str(t.get("status") or ""),
                "mode": str(t.get("mode") or ""),
                "output": str(t.get("result_summary") or ""),
                "error": str(t.get("error_message") or ""),
            })

        # Use local Qwen (0 cloud tokens) for natural human-friendly synthesis in live runs!
        if isinstance(self.runner, HeadlessCLIRunner) and crew_reports:
            qwen_cfg = settings.get("providers", {}).get("qwen", {})
            qwen_model = str(qwen_cfg.get("model") or "") or None
            synthesized = synthesize_pip_report(
                objective=objective,
                crew_reports=crew_reports,
                succeeded=succeeded,
                workspace_path=workspace_path,
                vcs_note=vcs_detail,
                extra_note=extra_note,
                model=qwen_model,
                api_key=resolve_qwen_api_key(),
                timeout_s=24,
            )
            if synthesized:
                return synthesized

        # Fast deterministic Markdown fallback (offline Qwen or unit tests) — NEVER slice mid-word!
        def _clean_block(text: str, max_len: int = 1200) -> str:
            t = text.strip()
            if len(t) <= max_len:
                return t
            cut = t[:max_len]
            # Prefer ending at a newline or sentence boundary, never chopping a word in half
            for sep in ("\n\n", "\n", ". "):
                idx = cut.rfind(sep)
                if idx > max_len * 0.55:
                    return cut[: idx + (1 if sep == ". " else 0)].rstrip() + "\n… *(expand the Corkboard card for full details)*"
            sp = cut.rfind(" ")
            return (cut[:sp] if sp > max_len * 0.5 else cut).rstrip() + "… *(expand the Corkboard card for full details)*"

        if succeeded:
            primary = next(
                (r["output"].strip() for r in reversed(crew_reports) if r["output"].strip()),
                "All tasks finished cleanly.",
            )
            change_reports = [
                r for r in crew_reports
                if (r["mode"] and r["mode"] != "read-only")
                or any(r["title"].lower().startswith(p) for p in ("[edit]", "[fix]", "[implement]", "[build]"))
            ]
            parts: list[str] = [f"### The Answer\n{_clean_block(primary)}"]

            if change_reports or vcs_detail:
                chg_lines: list[str] = []
                for r in change_reports:
                    st = r["status"].strip().lower()
                    out = r["output"].strip()
                    err = r["error"].strip()
                    if st in ("completed", "done", "succeeded") and out:
                        chg_lines.append(f"- **{r['agent']}** ({r['title']}): {_clean_block(out, 300)}")
                    elif st in ("completed", "done", "succeeded"):
                        chg_lines.append(f"- **{r['agent']}** ({r['title']}): finished without a detailed summary.")
                    else:
                        detail = _clean_block(err or out, 200) if (err or out) else "no outcome reported"
                        chg_lines.append(f"- **{r['agent']}** ({r['title']}): attempted ({r['status'] or 'unknown'}) — {detail}")
                if vcs_detail:
                    chg_lines.append(f"- 📦 {vcs_detail}")
                if chg_lines:
                    parts.append("### What Changed\n" + "\n".join(chg_lines))

            completed_count = sum(
                1 for r in crew_reports if r["status"].strip().lower() in ("completed", "done", "succeeded")
            )
            status_lines = [
                f"- {completed_count} of {len(crew_reports)} step(s) confirmed completed."
            ]
            if extra_note:
                status_lines.append(f"- ⚠️ {extra_note}")
            parts.append("### How Things Are Working\n" + "\n".join(status_lines))

            if len(crew_reports) > 1:
                note_blocks = [
                    f"#### {r['agent']} — {r['title']}\n{_clean_block(r['output'])}"
                    for r in crew_reports
                    if r["output"].strip()
                ]
                if note_blocks:
                    parts.append("### Team Notes\n\n" + "\n\n".join(note_blocks))
            return "\n\n".join(parts)

        err_lines = [
            f"- **{r['agent']}** ({r['title']}): {_clean_block(r['error'], 450)}"
            for r in crew_reports
            if r["error"].strip()
        ]
        parts = [
            "### The Answer\nWe ran into a snag before finishing your request.",
            "### How Things Are Working\n" + (
                "\n".join(err_lines) if err_lines else "- A step did not complete cleanly."
            ),
            "### Next Steps\n- Check the Corkboard card or Monitor logs for what happened, then retry or adjust the request.",
        ]
        return "\n\n".join(parts)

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

    @staticmethod
    def _detect_stage(title: str, mode: str) -> str:
        low = (title or "").strip().lower()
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
    ) -> RunResult:
        """Execute one agent dispatch with live progress bubbles, SSD logs, and Qwen overflow continuations."""
        max_continuations = 2 if provider == "qwen" else 0
        attempt_prompt = prompt
        completed_steps: list[str] = []
        result: RunResult | None = None
        live_n_ctx = (get_live_qwen_ctx() if isinstance(self.runner, HeadlessCLIRunner) else 32768) if provider == "qwen" else None

        for cont_idx in range(max_continuations + 1):
            dispatch_id = self.store.record_dispatch_start(
                task_id=task_id, run_id=run_id, office_id=office_id, agent_id=provider, model=model_name, effort=eff_name
            )
            cancel_ev = threading.Event()
            with self._cancel_lock:
                self._cancel_events.setdefault(office_id, []).append(cancel_ev)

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
                            active_task_id=task_id, mirror_to_chat=True, run_id=run_id,
                        )
                    elif "github" in tname:
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"🐙 GitHub search: {short_tgt}",
                            active_task_id=task_id, mirror_to_chat=True, run_id=run_id,
                        )
                    elif any(k in tname for k in ("fetch_url", "read_url")):
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"🔗 Fetching URL: {short_tgt}",
                            active_task_id=task_id, mirror_to_chat=True, run_id=run_id,
                        )
                    elif any(k in tname for k in ("read", "grep", "glob", "search", "list", "view", "find")):
                        self.store.set_agent_presence(
                            office_id, presence_id, state="reading_kg", station="cabinet",
                            bubble=f"📖 Reading {short_tgt or tname}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    else:
                        is_big = any(k in tname for k in ("edit", "write", "patch", "replace", "shell", "bash"))
                        self.store.set_agent_presence(
                            office_id, presence_id, state=work_state,
                            bubble=f"🛠️ {tname} {short_tgt}".strip(),
                            active_task_id=task_id, mirror_to_chat=is_big, run_id=run_id,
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
                    })
                result = self.runner.execute(**exec_kwargs)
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
        self.store.update_task(task_id, status="dispatched", increment_attempts=True)
        self.store.set_agent_presence(
            office_id, "orchestrator", state="coding", station="whiteboard",
            bubble="🧪 Running automated tests (0 LLM tokens)...", active_task_id=task_id,
        )

        test_res = run_deterministic_test_stage(workspace, timeout_s=min(120, timeout_s))
        if test_res["ok"]:
            summary = f"PASSED ({test_res['command']}, {test_res['duration_s']}s, 0 LLM tokens)\n{test_res['output'][-800:]}"
            self.store.update_task(task_id, status="completed", result_summary=summary)
            self.store.post_message(
                office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="worker_done",
                body=f"🧪 [test] PASSED in {test_res['duration_s']}s (0 LLM tokens): `{test_res['command']}`",
            )
            return True

        # Tests FAILED — compress verbose error trace with free local Qwen (0 cloud tokens!) before escalating!
        pstate = run_context.setdefault("pipeline_state", {})
        compressed_err = test_res["output"][-2200:]
        if isinstance(self.runner, HeadlessCLIRunner) and settings["providers"]["qwen"]["enabled"] and len(test_res["output"]) > 700:
            compressed_err = compress_log_with_qwen(
                raw_log=test_res["output"],
                objective=run_context.get("objective", ""),
                label=test_res["command"],
                api_key=resolve_qwen_api_key(),
            )
        pstate["test_status"] = f"FAILED ({test_res['command']}): {compressed_err[:600]}"
        last_editor = run_context.get("last_editor_provider")
        ladder = build_stage_escalation_ladder("edit", settings, mode="edit", allow_high_cost=allow_high_cost)
        # Prefer cheapest paid agents (Nova/Bolt) above whoever wrote the failing edit; keep Claude in reserve!
        paid_first = (
            [c for c in ladder if c["provider"] == "gemini"]
            + [c for c in ladder if c["provider"] == "codex"]
            + [c for c in ladder if c["provider"] == "claude"]
            + [c for c in ladder if c["provider"] == "qwen"]
        )
        fix_candidates = [c for c in paid_first if c["provider"] != last_editor] or paid_first
        for cand in fix_candidates[:2]:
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
                f"=== COMPRESSED TEST FAILURE ({test_res['command']}) ===\n{compressed_err}\n\n"
                f"=== CURRENT GIT DIFF ===\n{diff_info['diff'] or '(no diff)'}\n\n"
                "Fix the root cause cleanly with exact targeted edits so the test suite passes. Reply concisely with what you fixed."
            )
            fix_res = self._dispatch_once(
                office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                provider=p, model_name=cand["model"], eff_name=cand["effort"], mode="edit",
                prompt=fix_prompt, presence_id=p, creature=cname, work_state="coding",
                allow_high_cost=allow_high_cost, timeout_s=timeout_s, original_task_prompt=fix_prompt,
            )
            self.store.set_agent_presence(office_id, p, state="sleeping", station="nap_zone", bubble="Zzz...")
            if fix_res.ok or fix_res.timed_out:
                if fix_res.ok:
                    run_context["last_editor_provider"] = p
                # Even on timeout, the fixer may have already saved a working fix on disk — re-check CI (0 tokens) before escalating!
                test_res = run_deterministic_test_stage(workspace, timeout_s=min(120, timeout_s))
                if test_res["ok"]:
                    run_context["last_editor_provider"] = p
                    summary = f"PASSED after escalated fix by {cname} ({cand['model']}/{cand['effort']}, {test_res['duration_s']}s)\n{test_res['output'][-800:]}"
                    self.store.update_task(task_id, status="completed", result_summary=summary)
                    self.store.post_message(
                        office_id=office_id, run_id=run_id, sender="Pip", recipient="all", msg_type="worker_done",
                        body=f"🧪 [test] PASSED after escalated fix by {cname} ({test_res['duration_s']}s): `{test_res['command']}`",
                    )
                    return True
                # Refresh error snippet so the next fixer never chases a stale failure
                compressed_err = test_res["output"][-2200:]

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

        # Tier-0 zero-LLM-token deterministic Test stage!
        if provider == "orchestrator" or stage == "test":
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
            self.store.update_task(task_id, status="dispatched", increment_attempts=True)

            self.store.set_agent_presence(
                office_id, presence_id, state="reading_kg", station="cabinet", bubble=f"Looking up '{task['title'][:24]}' in KG...", active_task_id=task_id
            )
            kg_budget = int(settings["tuning"]["kg_packet_chars"])
            # Use Tier-0 SSD Search Dossier (0 tokens!) for search/plan AND direct Turbo edits!
            if stage in ("search", "plan") or (stage == "edit" and not task["deps"]):
                dossier_info = build_tier0_search_dossier(
                    self.store, office_id, workspace, ctx_bag.get("objective") or task["prompt"], max_chars=max(kg_budget, 2800)
                )
                kg_text = dossier_info["dossier"]
                kg_matched_files = dossier_info["matched_files"]
                kg_est_tok = dossier_info["est_tokens"]
            elif stage == "review":
                diff_info = get_git_diff_summary(workspace, max_chars=5000)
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
                dep_objs = [by_id[d] for d in task["deps"] if d in by_id and by_id[d].get("result_summary")]
                # For [edit], if [plan] Blueprint succeeded, prioritize [plan] + [plan] Checks and skip duplicating
                # raw [search] excerpts so Mochi's context stays super lean and fast!
                has_plan = any(str(d["title"]).startswith("[plan]") and "Checks:" not in str(d["title"]) for d in dep_objs)
                parts = []
                for dep in dep_objs:
                    if stage == "edit" and has_plan and str(dep["title"]).startswith("[search]"):
                        continue
                    parts.append(f"[Teammate handoff — {dep['title']}]:\n{dep['result_summary'][:5500]}")
                if parts:
                    has_blueprint = True
                    upstream_notes = "\n\n=== TEAMMATE HANDOFF ===\n" + "\n\n".join(parts)

            if stage == "review":
                # Also attach Wave-1 [plan] Checks acceptance criteria (if present in this run) so [review] verifies every single item!
                for t_other in by_id.values():
                    if "Checks:" in str(t_other.get("title") or "") and t_other.get("result_summary"):
                        upstream_notes += f"\n\n=== ACCEPTANCE CHECKLIST ===\n{t_other['result_summary'][:2200]}"
                        break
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
                "Apply the exact TARGET -> REPLACEMENT edits from TEAMMATE HANDOFF directly using `edit`/`write_file` "
                "(do NOT scan directories or re-read unrelated files). Then reply concisely with the exact files changed."
                if (has_blueprint and task["mode"] != "read-only")
                else "Respond concisely with verified facts and exact file paths."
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
                if provider != "qwen":
                    ladder = [c for c in ladder if c["provider"] != "qwen"] + [c for c in ladder if c["provider"] == "qwen"]
                for cand in ladder:
                    if not any(
                        a["provider"] == cand["provider"] and a["model"] == cand["model"] and a["effort"] == cand["effort"]
                        for a in attempts_plan
                    ):
                        attempts_plan.append(cand)
                attempts_plan = attempts_plan[:3]

            work_state = "reviewing" if (stage == "review" or task["deps"]) else "coding"
            active_presence = presence_id
            active_creature = creature
            active_provider = provider
            last_err = ""
            result: RunResult | None = None
            tried_providers: set[str] = set()
            esc_idx = 0

            while esc_idx < len(attempts_plan) and esc_idx < 5:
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
                    # Put previous failed critter back to sleep and announce escalation in Lounge Chat!
                    if active_presence != cur_pres and not is_ephemeral:
                        self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
                    self.store.post_message(
                        office_id=office_id, run_id=run_id, sender="Pip", recipient=cur_cname, msg_type="chat",
                        body=f"⬆️ Escalating [{stage}] from {active_creature} → {cur_cname} ({cur_mod}/{cur_eff}) after: {last_err[:180]}",
                    )

                active_presence = cur_pres
                active_creature = cur_cname
                active_provider = cur_prov
                tried_providers.add(cur_prov)

                self.store.set_agent_presence(
                    office_id, active_presence, state=work_state,
                    bubble=f"Working ({cur_mod} · ~{kg_est_tok} tok)", active_task_id=task_id,
                )
                prompt_text = _assemble_prompt_for(cur_prov, extra_failure_note=last_err if esc_idx > 0 else "")
                if stage == "edit" and esc_idx == 0 and isinstance(self.runner, HeadlessCLIRunner):
                    chk = create_pre_edit_checkpoint(workspace, ctx_bag.get("objective") or task["prompt"])
                    if chk.get("checkpoint_created"):
                        self.store.post_message(
                            office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="chat",
                            body=f"🛡️ Saved pre-edit git checkpoint `{chk['sha']}` before editing (rollback: `{chk['rollback_cmd']}`).",
                        )
                raw_allow_high = ctx_bag.get("allow_high_override")
                auto_high_ok = (
                    raw_allow_high is not False
                    and bool(settings["tuning"].get("adaptive_effort", True))
                    and cur_prov in ("gemini", "codex")
                    and cur_eff == "high"
                    and stage in ("edit", "plan")
                    and classify_task_complexity(ctx_bag.get("objective") or task["prompt"]) == "complex"
                )
                eff_allow_high = allow_high_cost or auto_high_ok
                before_diff = get_git_diff_summary(workspace, max_chars=200) if (stage == "edit" and isinstance(self.runner, HeadlessCLIRunner)) else None
                result = self._dispatch_once(
                    office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                    provider=cur_prov, model_name=cur_mod, eff_name=cur_eff, mode=task["mode"],
                    prompt=prompt_text, presence_id=active_presence, creature=active_creature,
                    work_state=work_state, allow_high_cost=eff_allow_high, timeout_s=timeout_s,
                    original_task_prompt=task["prompt"],
                )
                # Guard: if [edit] claims success on a real repo without modifying ANY file (and didn't prove "already implemented"),
                # treat it as an incomplete edit so the Escalation Ladder retries on the next tier!
                if (
                    result.ok
                    and stage == "edit"
                    and before_diff is not None
                    and esc_idx + 1 < len(attempts_plan)
                ):
                    after_diff = get_git_diff_summary(workspace, max_chars=200)
                    low_out = (result.output or "").lower()
                    no_changes_claimed = ("no changes needed" in low_out) or ("already implemented" in low_out) or ("already displays" in low_out)
                    if not after_diff["changed_files"] and not no_changes_claimed:
                        last_err = "Previous editor finished without modifying any files on disk."
                        result = RunResult(
                            ok=False, agent=cur_prov, model=cur_mod, effort=cur_eff,
                            exit_code=1, duration_s=result.duration_s, output=result.output,
                            stderr_tail=last_err, log_path=result.log_path,
                        )
                if result.ok:
                    break

                last_err = result.stderr_tail or f"Exited with code {result.exit_code}"
                # Reactive Quota Guard: if this paid provider hit a runtime 429 / credit limit,
                # put it on cooldown and dynamically reroute to the next healthy provider (even on 1-task runs!)
                if cur_prov in ("gemini", "codex", "claude") and is_quota_exhausted_error(last_err):
                    self._mark_quota_exhausted(cur_prov)
                    new_eff_settings, new_q = self._effective_settings_for_quotas(settings)
                    r_plan = plan_quota_reroute(new_q["exhausted"])
                    order = r_plan["review_order"] if stage == "review" else r_plan["edit_order"]
                    next_prov = next(
                        (p for p in order if p not in tried_providers and new_eff_settings["providers"].get(p, {}).get("enabled")),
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

            if result.ok:
                if stage == "edit" or task["mode"] != "read-only":
                    ctx_bag["last_editor_provider"] = active_provider

                # If [review] flagged CHANGES_REQUIRED (even wrapped in markdown backticks/bold!),
                # run up to 2 targeted escalated fixes (Nova first, then Bolt) + re-test!
                # NEVER falsely mark the review PASSED if fixes fail!
                _rev_head = result.output.strip().lstrip("`*#_> \t\r\n").upper()
                if stage == "review" and _rev_head.startswith("CHANGES_REQUIRED"):
                    ctx_bag.setdefault("pipeline_state", {})["review_status"] = "CHANGES_REQUIRED"
                    fix_ladder = build_stage_escalation_ladder("edit", settings, mode="edit", allow_high_cost=allow_high_cost)
                    # Prefer cheapest fast paid agents (Nova first, then Bolt) to resolve blocking review findings; keep Claude in reserve!
                    gem_fix = [c for c in fix_ladder if c["provider"] == "gemini"]
                    codex_fix = [c for c in fix_ladder if c["provider"] == "codex"]
                    claude_fix = [c for c in fix_ladder if c["provider"] == "claude"]
                    fix_order = (gem_fix + codex_fix + [c for c in fix_ladder if c["provider"] == "qwen"] + claude_fix)[:2]
                    fixed_ok = False
                    last_fix_err = "Review requested changes that could not be resolved."
                    review_feedback = result.output[:3500]
                    total_fix_dur = 0.0
                    last_fix_log = result.log_path
                    if isinstance(self.runner, HeadlessCLIRunner) and fix_order:
                        for fc in fix_order:
                            fc_name = CREW_BY_ID[fc["provider"]].creature_name
                            self.store.post_message(
                                office_id=office_id, run_id=run_id, sender="Pip", recipient=fc_name, msg_type="chat",
                                body=f"🧐 Review requested changes — waking {fc_name} ({fc['model']}/{fc['effort']}) to resolve and re-test!",
                            )
                            fix_prompt = (
                                f"Address these exact blocking review issues for: {ctx_bag.get('objective', '')}\n\n"
                                f"=== REVIEW FEEDBACK ===\n{review_feedback}\n\n"
                                "Spend at most 3-4 quick reads, apply exact targeted fixes now, and summarize what changed."
                            )
                            fix_res = self._dispatch_once(
                                office_id=office_id, run_id=run_id, task_id=task_id, workspace=workspace,
                                provider=fc["provider"], model_name=fc["model"], eff_name=fc["effort"], mode="edit",
                                prompt=fix_prompt, presence_id=fc["provider"], creature=fc_name, work_state="coding",
                                allow_high_cost=allow_high_cost, timeout_s=timeout_s, original_task_prompt=fix_prompt,
                            )
                            total_fix_dur += fix_res.duration_s
                            last_fix_log = fix_res.log_path or last_fix_log
                            self.store.set_agent_presence(office_id, fc["provider"], state="sleeping", station="nap_zone", bubble="Zzz...")
                            if fix_res.ok:
                                retest = run_deterministic_test_stage(workspace, timeout_s=min(60, timeout_s))
                                if retest["ok"]:
                                    fixed_ok = True
                                    ctx_bag["pipeline_state"]["review_status"] = f"FIXED_BY_{fc_name}"
                                    result = RunResult(
                                        ok=True, agent=active_provider, model=result.model, effort=result.effort,
                                        exit_code=0, duration_s=result.duration_s + total_fix_dur,
                                        output=f"Review flagged issues -> fixed by {fc_name} -> re-test PASSED:\n{fix_res.output[:1200]}",
                                        stderr_tail="",
                                        log_path=last_fix_log,
                                    )
                                    break
                                last_fix_err = f"Fix by {fc_name} broke tests: {retest['output'][-500:]}"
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

            if result.ok:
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
                if is_ephemeral:
                    self.store.set_agent_presence(office_id, active_presence, state="walking", station="door", bubble="Heading out, bye!")
                    time.sleep(0.15)
                    self.store.despawn_subagent(office_id, active_presence)
                else:
                    self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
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
            if is_ephemeral:
                self.store.despawn_subagent(office_id, active_presence)
            else:
                self.store.set_agent_presence(office_id, active_presence, state="sleeping", station="nap_zone", bubble="Zzz...")
            return False
        finally:
            if lease_paths:
                self.store.release_leases(office_id, task_id)
