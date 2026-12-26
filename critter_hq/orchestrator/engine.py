"""Pip the Owl — Deterministic & LLM-plannable DAG orchestrator with per-task model/effort routing, dynamic critters, and warm groupchat."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from critter_hq.core.context_guard import (
    build_continuation_prompt,
    guard_and_compact_prompt,
    is_context_overflow,
)
from critter_hq.core.models import CREW_BY_ID
from critter_hq.core.policy import (
    CIRCUIT_BREAKER_LIMIT,
    DEFAULT_QWEN_BASE_URL,
    classify_task_type,
    normalize_agent,
    resolve_route,
)
from critter_hq.kg.indexer import index_office_workspace
from critter_hq.kg.query import build_context_packet
from critter_hq.runners.cli_runner import (
    AgentRunner,
    HeadlessCLIRunner,
    RunResult,
    get_live_qwen_ctx,
    resolve_qwen_api_key,
)
from critter_hq.store.db import CritterStore


class OfficeOrchestrator:
    """Coordinates permanent crew and dynamically spawned sub-agent critters inside an Office."""

    def __init__(self, store: CritterStore, runner: AgentRunner | None = None, log_dir: Path | None = None) -> None:
        self.store = store
        self.runner: AgentRunner = runner or HeadlessCLIRunner()
        self.log_dir = log_dir or (store.db_path.parent / "logs")
        self.checkpoint_dir = store.db_path.parent / "checkpoints"
        self._bg_threads: list[threading.Thread] = []
        self._cancel_lock = threading.Lock()
        self._cancel_events: dict[str, list[threading.Event]] = {}

    def stop_office_runs(self, office_id: str) -> int:
        """Signal all currently running agent subprocesses in this office to stop cleanly."""
        with self._cancel_lock:
            events = list(self._cancel_events.get(office_id, []))
        for ev in events:
            ev.set()
        if events:
            self.store.post_message(
                office_id=office_id,
                sender="Pip",
                recipient="all",
                msg_type="chat",
                body=f"Boss hit Stop — signaling {len(events)} active agent process(es) to wrap up now.",
            )
        return len(events)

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
    ) -> list[dict[str, Any]] | None:
        oid = office["office_id"]
        enabled_provs = [p for p, cfg in settings["providers"].items() if cfg.get("enabled")]
        if not enabled_provs or planner_agent not in enabled_provs:
            return None
        route = resolve_route(settings, task_type="analysis", explicit_provider=planner_agent)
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
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Deterministically plan a Run + Task DAG strictly honoring disabled agents & per-task model/effort policy."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        settings = office["settings"]
        strategy_key = strategy.strip().lower()
        orch_mode = office.get("orchestrator_mode") or "deterministic"
        inferred_type = task_type or classify_task_type(objective)
        run = self.store.create_run(office_id, objective, strategy=strategy_key)
        run_id = run["run_id"]
        leases = list(lease_paths or [])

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

        if strategy_key == "auto" and orch_mode in ("llm-qwen", "llm-gemini"):
            planner = "qwen" if orch_mode == "llm-qwen" else "gemini"
            planned = self._llm_decompose_tasks(
                office=office, planner_agent=planner, objective=objective, mode=mode, settings=settings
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

        def _blueprint_prompt(obj: str) -> str:
            return (
                "Write a precise, copy-paste-ready IMPLEMENTATION BLUEPRINT for a small local coding agent (Mochi) "
                "to execute with exact `edit`/`write_file` tool calls. Do NOT modify any files yourself.\n"
                "Inspect the exact relevant files first, then output ONLY:\n"
                "1. Exact relative file path(s) to edit\n"
                "2. For each edit: exact TARGET snippet (copied verbatim from the file) and exact REPLACEMENT snippet\n"
                "3. Exact single verification command to run (e.g. pytest / unittest / python -B scripts/ci.py)\n"
                "Keep it concise and 100% grounded in the real files — no vague advice.\n\n"
                f"TASK: {obj}"
            )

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
        if strategy_key == "auto":
            primary = resolve_route(
                settings,
                task_type=inferred_type,
                model_override=model,
                effort_override=effort,
                allow_high_cost=allow_high_cost,
            )
            # Planner -> Mochi pipeline for EDIT tasks: paid agent writes exact blueprint, free local Mochi implements!
            if mode != "read-only" and settings["providers"]["qwen"]["enabled"] and primary["provider"] == "qwen":
                planner_route = _pick_planner()
                if planner_route is not None:
                    coder_route = resolve_route(settings, task_type="coding", explicit_provider="qwen")
                    t1 = make_task(
                        f"Blueprint: {objective[:52]}",
                        _blueprint_prompt(objective),
                        planner_route,
                        "read-only",
                    )
                    t2 = make_task(
                        f"Implement: {objective[:52]}",
                        f"Execute the exact Implementation Blueprint from your teammate handoff to complete: {objective}",
                        coder_route,
                        mode,
                        deps=[t1["task_id"]],
                    )
                    tasks.extend([t1, t2])
                else:
                    tasks.append(make_task(objective[:72], objective, primary, mode))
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

        elif strategy_key in ("qwen-only", "qwen", "codex-only", "codex", "gemini-only", "gemini"):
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

        elif strategy_key in ("qwen-then-gemini", "qwen-then-codex"):
            reviewer_prov = "gemini" if strategy_key.endswith("gemini") else "codex"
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
            enabled = [p for p in ("qwen", "gemini", "codex") if settings["providers"][p]["enabled"]]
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
    ) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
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
            },
            daemon=True,
            name=f"critter-run-{run['run_id']}",
        )
        t.start()
        self._bg_threads.append(t)
        return {"run": run, "tasks": tasks}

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
    ) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        settings = office["settings"]
        eff_timeout = timeout_s or settings["tuning"]["task_timeout_s"]
        high_ok = settings["tuning"]["allow_high_cost"] if allow_high_cost is None else allow_high_cost
        workspace = Path(office["workspace_path"])

        self.store.set_agent_presence(
            office_id, "orchestrator", state="waking", station="boss_desk", bubble="Got your note, Boss! Checking the map..."
        )
        # Warm human-style Boss prompt + Pip acknowledgement in groupchat
        run_row = self.store.conn.execute("SELECT objective FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        objective_text = run_row["objective"] if run_row else run_id
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            sender="Boss",
            recipient="Pip",
            msg_type="boss",
            subject="Directive",
            body=objective_text,
        )

        index_office_workspace(self.store, office_id, workspace)

        all_succeeded = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="critter-worker") as pool:
            while True:
                tasks = self.store.list_tasks(office_id, run_id=run_id)
                by_id = {t["task_id"]: t for t in tasks}

                ready_batch: list[dict[str, Any]] = []
                for task in tasks:
                    if task["status"] == "pending":
                        dep_statuses = [by_id[d]["status"] for d in task["deps"] if d in by_id]
                        if any(s in ("failed", "circuit_broken") for s in dep_statuses):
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
                    )
                    for task, presence_id, is_ephemeral in wave_assignments
                ]
                for fut in concurrent.futures.as_completed(futures):
                    if not fut.result():
                        all_succeeded = False

        final_status = "completed" if all_succeeded else "failed"
        self.store.update_run_status(run_id, office_id, final_status)
        if all_succeeded:
            done_tasks = self.store.list_tasks(office_id, run_id=run_id)
            self.store.add_milestone(
                office_id,
                f"Completed: {objective_text[:80]}",
                kind="milestone",
                status="done",
                details=f"Run {run_id} finished {len(done_tasks)} task(s) for: {objective_text}",
            )
            wrap_msg = "All wrapped up! Pinned it on the milestone board 📌"
            self.store.set_agent_presence(
                office_id, "orchestrator", state="celebrating", station="whiteboard", bubble=wrap_msg
            )
            self.store.post_message(
                office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="worker_done", body=wrap_msg
            )
            time.sleep(0.15)
        else:
            snag_msg = "Hit a snag on that run — expand the Corkboard card or check Monitor logs for details."
            self.store.post_message(
                office_id=office_id, run_id=run_id, sender="Pip", recipient="Boss", msg_type="escalation", body=snag_msg
            )
        self.store.set_agent_presence(
            office_id,
            "orchestrator",
            state="sleeping",
            station="boss_desk",
            bubble="All wrapped up! Ready whenever you are." if all_succeeded else "Hit a snag — check chat!",
        )
        return {"run_id": run_id, "status": final_status, "tasks": self.store.list_tasks(office_id, run_id=run_id)}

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
    ) -> bool:
        task_id = task["task_id"]
        run_id = task["run_id"]
        provider, model_name, eff_name = self._unpack_assignment(task["assigned_agent"], settings)
        if effort_override:
            eff_name = effort_override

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
            kg_packet = build_context_packet(self.store, office_id, task["prompt"], max_chars=kg_budget)

            upstream_notes = ""
            has_blueprint = False
            if task["deps"]:
                parts = []
                for dep_id in task["deps"]:
                    dep = by_id.get(dep_id)
                    if dep and dep.get("result_summary"):
                        # Keep full exact edit blueprints (up to 6,000 chars) so Mochi never loses target/replacement blocks!
                        parts.append(f"[Teammate handoff]: {dep['result_summary'][:6000]}")
                if parts:
                    has_blueprint = True
                    upstream_notes = "\n\n=== TEAMMATE HANDOFF ===\n" + "\n".join(parts)

            # For solo Qwen runs without an upstream blueprint, pre-inject compact slices of top 2 matched files
            # so Mochi can edit directly instead of burning turns on broad glob/grep loops.
            snippet_block = ""
            if provider == "qwen" and not has_blueprint and kg_packet.get("matched_files"):
                chunks: list[str] = []
                total_chars = 0
                for rel in kg_packet["matched_files"][:2]:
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
                "(do NOT scan directories or re-read unrelated files). Then run the verification command and reply concisely "
                "with files changed and test result."
                if (provider == "qwen" and has_blueprint and task["mode"] != "read-only")
                else "Respond concisely with verified facts and exact file paths."
            )

            full_prompt = (
                f"{kg_packet['packet']}{snippet_block}{upstream_notes}\n\n"
                f"=== TASK ({task['mode']}) ===\n{task['prompt']}\n\n"
                f"{coder_guidance}"
            )

            # Pre-flight Zero-Loss Context Window Guard for local Qwen!
            live_n_ctx: int | None = None
            if provider == "qwen":
                live_n_ctx = get_live_qwen_ctx() if isinstance(self.runner, HeadlessCLIRunner) else 32768
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                preflight_path = self.checkpoint_dir / f"{stamp}-{task_id}-preflight.md"
                guarded = guard_and_compact_prompt(
                    kg_packet=f"{kg_packet['packet']}{snippet_block}",
                    upstream_notes=upstream_notes,
                    task_prompt=task["prompt"],
                    mode=task["mode"],
                    live_n_ctx=live_n_ctx,
                    checkpoint_file_hint=str(preflight_path),
                    footer_guidance=coder_guidance,
                )
                full_prompt = guarded["prompt"]
                if guarded["compacted"]:
                    preflight_path.write_text(guarded["full_untruncated"], encoding="utf-8")
                    self.store.save_checkpoint(
                        office_id=office_id,
                        run_id=run_id,
                        task_id=task_id,
                        agent_id=provider,
                        reason="preflight_compaction",
                        live_n_ctx=guarded["budget"].live_n_ctx,
                        estimated_tokens=guarded["original_estimated_tokens"],
                        file_path=str(preflight_path),
                        summary=f"Compacted ~{guarded['original_estimated_tokens']} -> ~{guarded['estimated_tokens']} tok (n_ctx={guarded['budget'].live_n_ctx})",
                    )
                    self.store.post_message(
                        office_id=office_id,
                        run_id=run_id,
                        sender=creature,
                        recipient="all",
                        msg_type="chat",
                        body=f"💾 Context guard saved full context to SSD checkpoint so nothing gets lost (compacted to ~{guarded['estimated_tokens']} tok).",
                    )

            work_state = "reviewing" if task["deps"] else "coding"
            self.store.set_agent_presence(
                office_id,
                presence_id,
                state=work_state,
                bubble=f"Working ({model_name} · ~{kg_packet['est_tokens']} tok KG)",
                active_task_id=task_id,
            )

            max_continuations = 2 if provider == "qwen" else 0
            attempt_prompt = full_prompt
            completed_steps: list[str] = []
            result: RunResult | None = None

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
                        short_tgt = Path(target).name if ("\\" in target or "/" in target) else target[:32]
                        completed_steps.append(f"{tname}: {short_tgt}" if short_tgt else tname)
                        if any(k in tname for k in ("read", "grep", "glob", "search", "list")):
                            self.store.set_agent_presence(
                                office_id, presence_id, state="reading_kg", station="cabinet",
                                bubble=f"📖 Reading {short_tgt or tname} ({int(elapsed)}s)",
                                active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                            )
                        else:
                            # Only meaningful mutations (edit/write/shell) announce in Group Chat!
                            is_big = any(k in tname for k in ("edit", "write", "patch", "shell", "bash"))
                            self.store.set_agent_presence(
                                office_id, presence_id, state=work_state,
                                bubble=f"🛠️ {tname} {short_tgt} ({int(elapsed)}s)".strip(),
                                active_task_id=task_id, mirror_to_chat=is_big, run_id=run_id,
                            )
                    elif kind == "thinking":
                        self.store.set_agent_presence(
                            office_id, presence_id, state=work_state,
                            bubble=f"💭 {summary[:72]}",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )
                    elif kind == "heartbeat":
                        self.store.set_agent_presence(
                            office_id, presence_id, state=work_state,
                            bubble=f"⏳ Working ({int(elapsed)}s · PID {ev.get('pid')})",
                            active_task_id=task_id, mirror_to_chat=False, run_id=run_id,
                        )

                try:
                    exec_kwargs: dict[str, Any] = {
                        "agent": provider,
                        "prompt": attempt_prompt,
                        "cwd": workspace,
                        "mode": task["mode"],
                        "model": model_name,
                        "effort": eff_name,
                        "timeout_s": timeout_s,
                        "allow_high_cost": allow_high_cost,
                    }
                    if isinstance(self.runner, HeadlessCLIRunner):
                        exec_kwargs.update({
                            "on_progress": on_progress,
                            "log_dir": self.log_dir,
                            "dispatch_id": dispatch_id,
                            "cancel_event": cancel_ev,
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

                # Runtime Context-Overflow Auto-Checkpoint & Clean Continuation!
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
                        original_task=task["prompt"],
                        checkpoint_path=str(chk_file),
                        partial_output=result.output,
                        completed_steps=completed_steps,
                        continuation_index=cont_idx + 1,
                    )
                    continue
                break

            assert result is not None

            if result.ok:
                self.store.update_task(task_id, status="completed", result_summary=result.output)
                self.store.set_agent_presence(
                    office_id, presence_id, state="chatting", station="lounge", bubble="Finished! Dropping my notes in chat ✨", active_task_id=task_id
                )
                self.store.post_message(
                    office_id=office_id,
                    run_id=run_id,
                    sender=creature,
                    recipient="Pip",
                    msg_type="worker_done",
                    subject=f"Done: {task['title']}",
                    body=result.output[:2000],
                )
                if is_ephemeral:
                    self.store.set_agent_presence(office_id, presence_id, state="walking", station="door", bubble="Heading out, bye!")
                    time.sleep(0.15)
                    self.store.despawn_subagent(office_id, presence_id)
                else:
                    self.store.set_agent_presence(office_id, presence_id, state="sleeping", station="nap_zone", bubble="Zzz...")
                return True

            err = result.stderr_tail or f"Exited with code {result.exit_code}"
            self.store.update_task(task_id, status="failed", error_message=err)
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender=creature,
                recipient="Pip",
                msg_type="escalation",
                subject=f"Blocked: {task['title']}",
                body=f"Ran into a snag here: {err[:900]}",
            )
            if is_ephemeral:
                self.store.despawn_subagent(office_id, presence_id)
            else:
                self.store.set_agent_presence(office_id, presence_id, state="sleeping", station="nap_zone", bubble="Zzz...")
            return False
        finally:
            if lease_paths:
                self.store.release_leases(office_id, task_id)
