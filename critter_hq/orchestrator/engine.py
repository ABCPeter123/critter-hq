"""Pip the Owl — Orca-inspired DAG orchestrator with dynamic sub-agent critters, configurable planner, KG packets, and leases."""
from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path
from typing import Any

from critter_hq.core.models import CREW_BY_ID
from critter_hq.core.policy import CIRCUIT_BREAKER_LIMIT, normalize_agent, validate_cost_policy
from critter_hq.kg.indexer import index_office_workspace
from critter_hq.kg.query import build_context_packet
from critter_hq.runners.cli_runner import AgentRunner, HeadlessCLIRunner, RunResult
from critter_hq.store.db import CritterStore


class OfficeOrchestrator:
    """Coordinates permanent crew and dynamically spawned sub-agent critters inside an Office."""

    def __init__(self, store: CritterStore, runner: AgentRunner | None = None) -> None:
        self.store = store
        self.runner: AgentRunner = runner or HeadlessCLIRunner()
        self._bg_threads: list[threading.Thread] = []

    def ensure_indexed(self, office_id: str) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        self.store.set_agent_presence(
            office_id, "orchestrator", state="reading_kg", station="cabinet", bubble="Organizing the file cabinets..."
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
        effort: str,
        allow_high_cost: bool,
    ) -> list[dict[str, Any]] | None:
        """Optionally let local Qwen or low-effort Gemini decompose a complex goal into 1-3 sub-agent tasks."""
        oid = office["office_id"]
        kg_pkt = build_context_packet(self.store, oid, objective, max_chars=1400)
        planner_prompt = (
            "You are Pip, the office orchestrator. Decompose the user's goal into 1 to 3 minimal, bounded tasks.\n"
            "Rules: Prefer local free 'qwen' for coding/analysis; add a read-only 'gemini' or 'codex' reviewer only if verification is genuinely needed.\n"
            "Return ONLY a JSON array of objects with keys: title, prompt, agent ('qwen'|'codex'|'gemini'), mode ('read-only'|'edit'), depends_on_prev (bool).\n\n"
            f"{kg_pkt['packet']}\n\nGOAL: {objective}"
        )
        self.store.set_agent_presence(
            oid, "orchestrator", state="coding", station="boss_desk", bubble=f"Planning DAG with {planner_agent}..."
        )
        res = self.runner.execute(
            agent=planner_agent,
            prompt=planner_prompt,
            cwd=Path(office["workspace_path"]),
            mode="read-only",
            effort=effort,
            timeout_s=90,
            allow_high_cost=allow_high_cost,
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
            ag = str(item.get("agent") or "qwen").lower()
            if ag not in ("qwen", "codex", "gemini"):
                ag = "qwen"
            validate_cost_policy(ag, effort, allow_high_cost)
            cleaned.append({
                "title": str(item.get("title") or objective)[:80],
                "prompt": str(item.get("prompt") or objective),
                "agent": ag,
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
        effort: str = "low",
        allow_high_cost: bool = False,
        lease_paths: list[str] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Create a Run and minimal Task DAG (deterministic 0-token by default, or LLM-planned if configured)."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        strategy_key = strategy.strip().lower()
        orch_mode = office.get("orchestrator_mode") or "deterministic"
        run = self.store.create_run(office_id, objective, strategy=strategy_key)
        run_id = run["run_id"]
        leases = list(lease_paths or [])

        # Optional LLM-assisted decomposition when Pip is set to llm-qwen or llm-gemini
        if strategy_key == "auto" and orch_mode in ("llm-qwen", "llm-gemini"):
            planner = "qwen" if orch_mode == "llm-qwen" else "gemini"
            planned = self._llm_decompose_tasks(
                office=office,
                planner_agent=planner,
                objective=objective,
                mode=mode,
                effort=effort,
                allow_high_cost=allow_high_cost,
            )
            if planned:
                tasks: list[dict[str, Any]] = []
                prev_id: str | None = None
                for spec in planned:
                    deps = [prev_id] if (spec["depends_on_prev"] and prev_id) else []
                    t = self.store.create_task(
                        run_id=run_id,
                        office_id=office_id,
                        title=spec["title"],
                        prompt=spec["prompt"],
                        assigned_agent=spec["agent"],
                        mode=spec["mode"],
                        deps=deps,
                        lease_paths=leases if spec["mode"] != "read-only" else [],
                    )
                    tasks.append(t)
                    prev_id = t["task_id"]
                return run, tasks

        if strategy_key == "auto":
            lower = objective.lower()
            if any(k in lower for k in ("review", "verify", "double-check", "audit", "second opinion")):
                strategy_key = "qwen-then-gemini"
            elif any(k in lower for k in ("architect", "refactor", "complex", "multi-file")):
                strategy_key = "qwen-then-codex"
            else:
                strategy_key = "qwen-only"

        tasks = []
        if strategy_key in ("qwen-only", "qwen"):
            tasks.append(
                self.store.create_task(
                    run_id=run_id,
                    office_id=office_id,
                    title=objective[:80],
                    prompt=objective,
                    assigned_agent="qwen",
                    mode=mode,
                    lease_paths=leases,
                )
            )
        elif strategy_key in ("codex-only", "codex"):
            validate_cost_policy("codex", effort, allow_high_cost)
            tasks.append(
                self.store.create_task(
                    run_id=run_id,
                    office_id=office_id,
                    title=objective[:80],
                    prompt=objective,
                    assigned_agent="codex",
                    mode=mode,
                    lease_paths=leases,
                )
            )
        elif strategy_key in ("gemini-only", "gemini"):
            validate_cost_policy("gemini", effort, allow_high_cost)
            tasks.append(
                self.store.create_task(
                    run_id=run_id,
                    office_id=office_id,
                    title=objective[:80],
                    prompt=objective,
                    assigned_agent="gemini",
                    mode=mode,
                    lease_paths=leases,
                )
            )
        elif strategy_key in ("qwen-then-gemini", "qwen-then-codex"):
            reviewer = "gemini" if strategy_key.endswith("gemini") else "codex"
            validate_cost_policy(reviewer, effort, allow_high_cost)
            t1 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Primary pass: {objective[:60]}",
                prompt=objective,
                assigned_agent="qwen",
                mode=mode,
                lease_paths=leases,
            )
            t2 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Independent review ({CREW_BY_ID[reviewer].creature_name})",
                prompt=f"Review the primary worker output for accuracy, risks, and missing evidence on: {objective}",
                assigned_agent=reviewer,
                mode="read-only",
                deps=[t1["task_id"]],
            )
            tasks.extend([t1, t2])
        elif strategy_key == "parallel-team":
            validate_cost_policy("gemini", effort, allow_high_cost)
            t1 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Local analysis: {objective[:50]}",
                prompt=objective,
                assigned_agent="qwen",
                mode="read-only",
            )
            t2 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Parallel verification: {objective[:50]}",
                prompt=f"Independently verify architecture and edge cases for: {objective}",
                assigned_agent="gemini",
                mode="read-only",
            )
            tasks.extend([t1, t2])
        elif strategy_key == "spawn-subagents":
            # Explicitly spawn 2 distinct sub-agent critters working in parallel (read-only)
            validate_cost_policy("gemini", effort, allow_high_cost)
            t1 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Sub-agent explore: {objective[:46]}",
                prompt=f"Explore relevant modules and summarize findings for: {objective}",
                assigned_agent="qwen",
                mode="read-only",
            )
            t2 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Sub-agent risks: {objective[:46]}",
                prompt=f"Check edge cases, dependencies, and test gaps for: {objective}",
                assigned_agent="gemini",
                mode="read-only",
            )
            tasks.extend([t1, t2])
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}. Use: auto, qwen-only, gemini-only, codex-only, "
                "qwen-then-gemini, qwen-then-codex, parallel-team, spawn-subagents."
            )

        return run, tasks

    def submit_prompt_async(
        self,
        *,
        office_id: str,
        objective: str,
        strategy: str = "auto",
        mode: str = "read-only",
        effort: str = "low",
        allow_high_cost: bool = False,
        timeout_s: int = 180,
        spawn_as_subagents: bool = False,
    ) -> dict[str, Any]:
        run, tasks = self.plan_tasks(
            office_id=office_id,
            objective=objective,
            strategy=strategy,
            mode=mode,
            effort=effort,
            allow_high_cost=allow_high_cost,
        )
        use_subagents = spawn_as_subagents or strategy.strip().lower() == "spawn-subagents"
        t = threading.Thread(
            target=self.execute_run,
            kwargs={
                "office_id": office_id,
                "run_id": run["run_id"],
                "effort": effort,
                "allow_high_cost": allow_high_cost,
                "timeout_s": timeout_s,
                "spawn_as_subagents": use_subagents,
            },
            daemon=True,
            name=f"critter-run-{run['run_id']}",
        )
        t.start()
        self._bg_threads.append(t)
        return {"run": run, "tasks": tasks}

    def execute_run(
        self,
        *,
        office_id: str,
        run_id: str,
        effort: str = "low",
        allow_high_cost: bool = False,
        timeout_s: int = 180,
        spawn_as_subagents: bool = False,
    ) -> dict[str, Any]:
        """Execute a Run's Task DAG, spawning distinct sub-agent critters whenever extra workers are needed."""
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        workspace = Path(office["workspace_path"])

        self.store.set_agent_presence(
            office_id, "orchestrator", state="waking", station="boss_desk", bubble="Got Boss's prompt! Checking files..."
        )
        self.store.post_message(
            office_id=office_id,
            run_id=run_id,
            sender="boss",
            recipient="orchestrator",
            msg_type="dispatch",
            subject="New directive",
            body=f"Starting run {run_id}",
        )

        index_office_workspace(self.store, office_id, workspace)

        all_succeeded = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="critter-worker") as pool:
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

                # Determine whether each task uses a permanent crew member or spawns its own new sub-agent critter!
                presence_by_id = {p["agent_id"]: p for p in self.store.get_office_presence(office_id)}
                claimed_permanent: set[str] = set()
                wave_assignments: list[tuple[dict[str, Any], str, bool]] = []
                woken_labels: list[str] = []

                for task in ready_batch:
                    provider = normalize_agent(task["assigned_agent"])
                    perm = presence_by_id.get(provider)
                    perm_busy = (perm is not None and perm["state"] != "sleeping") or (provider in claimed_permanent)
                    if spawn_as_subagents or perm_busy:
                        sub_prof = self.store.spawn_subagent(
                            office_id,
                            provider=provider,
                            role_label=f"Sub-agent ({provider})",
                            active_task_id=task["task_id"],
                            bubble=f"Hi! I'm {provider} sub-agent on '{task['title'][:22]}'!",
                        )
                        wave_assignments.append((task, sub_prof.agent_id, True))
                        woken_labels.append(sub_prof.creature_name)
                    else:
                        claimed_permanent.add(provider)
                        wave_assignments.append((task, provider, False))
                        woken_labels.append(CREW_BY_ID[provider].creature_name)

                self.store.set_agent_presence(
                    office_id,
                    "orchestrator",
                    state="chatting",
                    station="lounge",
                    bubble=f"Waking {', '.join(woken_labels)}! Others keep napping.",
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
                        effort=effort,
                        allow_high_cost=allow_high_cost,
                        timeout_s=timeout_s,
                    )
                    for task, presence_id, is_ephemeral in wave_assignments
                ]
                for fut in concurrent.futures.as_completed(futures):
                    if not fut.result():
                        all_succeeded = False

        final_status = "completed" if all_succeeded else "failed"
        self.store.update_run_status(run_id, office_id, final_status)
        if all_succeeded:
            self.store.add_milestone(
                office_id,
                f"Completed run {run_id}",
                kind="milestone",
                status="done",
                details=f"Finished {len(self.store.list_tasks(office_id, run_id=run_id))} task(s) cleanly.",
            )
            self.store.set_agent_presence(
                office_id, "orchestrator", state="celebrating", station="whiteboard", bubble="All done! Updated the milestone board!"
            )
            time.sleep(0.15)
        self.store.set_agent_presence(
            office_id,
            "orchestrator",
            state="sleeping",
            station="boss_desk",
            bubble="Ready for orders!" if all_succeeded else "Run had a blocker — check groupchat.",
        )
        return {"run_id": run_id, "status": final_status, "tasks": self.store.list_tasks(office_id, run_id=run_id)}

    def run_office_demo_async(self, office_id: str) -> dict[str, Any]:
        """Run a 0-token visual choreography preview spawning 2 sub-agent critters through the doorway."""
        def _demo() -> None:
            self.store.set_agent_presence(
                office_id, "orchestrator", state="waking", station="boss_desk", bubble="Demo time! Calling two sub-agents..."
            )
            time.sleep(0.8)
            sub1 = self.store.spawn_subagent(
                office_id, provider="qwen", role_label="KG Scout (qwen)", bubble="Just arrived! Heading to cabinets!"
            )
            sub2 = self.store.spawn_subagent(
                office_id, provider="gemini", role_label="Test Reviewer (gemini)", bubble="Popped in! Ready to review!"
            )
            self.store.post_message(
                office_id=office_id,
                sender="orchestrator",
                recipient="all",
                msg_type="chat",
                body=f"Pip welcomed {sub1.creature_name} & {sub2.creature_name} into the office! (0-token visual demo)",
            )
            time.sleep(1.1)
            self.store.set_agent_presence(
                office_id, sub1.agent_id, state="reading_kg", station="cabinet", bubble="Pulling compact KG slice (~180 tok)..."
            )
            self.store.set_agent_presence(
                office_id, sub2.agent_id, state="reading_kg", station="whiteboard", bubble="Checking milestone roadmap..."
            )
            time.sleep(1.8)
            self.store.set_agent_presence(
                office_id, sub1.agent_id, state="coding", station="desk_qwen", bubble="Typing clean patch at desk!"
            )
            self.store.set_agent_presence(
                office_id, sub2.agent_id, state="reviewing", station="desk_gemini", bubble="Verifying blast radius & tests!"
            )
            time.sleep(2.0)
            self.store.set_agent_presence(
                office_id, sub1.agent_id, state="chatting", station="lounge", bubble="Tea break — handing diff to reviewer!"
            )
            self.store.set_agent_presence(
                office_id, sub2.agent_id, state="chatting", station="lounge", bubble="Looks spotless! VERIFIED!"
            )
            self.store.post_message(
                office_id=office_id,
                sender=sub2.creature_name,
                recipient=sub1.creature_name,
                msg_type="worker_done",
                body="Demo review passed! Both sub-agents heading out cleanly.",
            )
            time.sleep(1.8)
            self.store.set_agent_presence(
                office_id, sub1.agent_id, state="walking", station="door", bubble="Bye everyone!"
            )
            self.store.set_agent_presence(
                office_id, sub2.agent_id, state="walking", station="door", bubble="See you next task!"
            )
            time.sleep(1.1)
            self.store.despawn_subagent(office_id, sub1.agent_id)
            self.store.despawn_subagent(office_id, sub2.agent_id)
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
        effort: str,
        allow_high_cost: bool,
        timeout_s: int,
    ) -> bool:
        task_id = task["task_id"]
        run_id = task["run_id"]
        provider = normalize_agent(task["assigned_agent"])
        presence_rows = {p["agent_id"]: p for p in self.store.get_office_presence(office_id)}
        creature = presence_rows.get(presence_id, {}).get("profile", {}).get("creature_name") or CREW_BY_ID[provider].creature_name

        if task["attempts"] >= CIRCUIT_BREAKER_LIMIT:
            self.store.update_task(task_id, status="circuit_broken", error_message="Circuit breaker tripped after 3 attempts.")
            self.store.set_agent_presence(office_id, presence_id, state="blocked", bubble="Circuit breaker tripped!")
            return False

        lease_paths = task["lease_paths"] if task["mode"] != "read-only" else []
        if lease_paths:
            acquired, conflicts = self.store.acquire_leases(office_id, task_id, presence_id, lease_paths)
            if not acquired:
                msg = f"Lease conflict on {', '.join(conflicts)} — waiting to avoid stomping files."
                self.store.post_message(
                    office_id=office_id, run_id=run_id, sender=creature, recipient="orchestrator", msg_type="escalation", subject="Lease conflict", body=msg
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
                office_id, presence_id, state="reading_kg", station="cabinet", bubble=f"Checking KG: {task['title'][:30]}", active_task_id=task_id
            )
            kg_packet = build_context_packet(self.store, office_id, task["prompt"], max_chars=2200)

            upstream_notes = ""
            if task["deps"]:
                parts = []
                for dep_id in task["deps"]:
                    dep = by_id.get(dep_id)
                    if dep and dep.get("result_summary"):
                        parts.append(f"[Upstream {dep['assigned_agent']}]: {dep['result_summary'][:1400]}")
                if parts:
                    upstream_notes = "\n\n=== UPSTREAM HANDOFF ===\n" + "\n".join(parts)

            full_prompt = (
                f"{kg_packet['packet']}{upstream_notes}\n\n"
                f"=== TASK ({task['mode']}) ===\n{task['prompt']}\n\n"
                "Respond concisely with verified facts and exact file paths."
            )

            work_state = "reviewing" if task["deps"] else "coding"
            self.store.set_agent_presence(
                office_id,
                presence_id,
                state=work_state,
                bubble=f"Working (~{kg_packet['est_tokens']} tok KG)...",
                active_task_id=task_id,
            )
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender=creature,
                recipient="all",
                msg_type="chat",
                subject=task["title"],
                body=f"{creature} ({provider}) picked up '{task['title']}' with {kg_packet['matched_count']} KG hits (~{kg_packet['est_tokens']} tokens).",
            )

            dispatch_id = self.store.record_dispatch_start(
                task_id=task_id, run_id=run_id, office_id=office_id, agent_id=provider, model="", effort=effort
            )
            result: RunResult = self.runner.execute(
                agent=provider,
                prompt=full_prompt,
                cwd=workspace,
                mode=task["mode"],
                effort=effort,
                timeout_s=timeout_s,
                allow_high_cost=allow_high_cost,
            )
            self.store.record_dispatch_end(
                dispatch_id=dispatch_id,
                status="succeeded" if result.ok else "failed",
                duration_s=result.duration_s,
                output_text=result.output,
                error_text=result.stderr_tail,
            )

            if result.ok:
                self.store.update_task(task_id, status="completed", result_summary=result.output)
                self.store.set_agent_presence(
                    office_id, presence_id, state="chatting", station="lounge", bubble="Done! Sharing report in chat.", active_task_id=task_id
                )
                self.store.post_message(
                    office_id=office_id,
                    run_id=run_id,
                    sender=creature,
                    recipient="orchestrator",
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
                recipient="orchestrator",
                msg_type="escalation",
                subject=f"Failed: {task['title']}",
                body=err[:1000],
            )
            if is_ephemeral:
                self.store.despawn_subagent(office_id, presence_id)
            else:
                self.store.set_agent_presence(office_id, presence_id, state="sleeping", station="nap_zone", bubble="Zzz...")
            return False
        finally:
            if lease_paths:
                self.store.release_leases(office_id, task_id)
