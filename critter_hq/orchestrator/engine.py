"""Pip the Owl — Orca-inspired DAG orchestrator with KG packets, file leases, circuit breaker, and office choreography."""
from __future__ import annotations

import concurrent.futures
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
    """Coordinates creatures inside an Office with zero conflicts, KG compression, and wake/sleep efficiency."""

    def __init__(self, store: CritterStore, runner: AgentRunner | None = None) -> None:
        self.store = store
        self.runner: AgentRunner = runner or HeadlessCLIRunner()
        self._bg_threads: list[threading.Thread] = []

    def ensure_indexed(self, office_id: str) -> dict[str, Any]:
        office = self.store.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        self.store.set_agent_presence(
            office_id, "orchestrator", state="reading_kg", station="cabinet", bubble="Refreshing the file cabinets..."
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
        """Create a Run and minimal Task DAG so unneeded creatures stay asleep."""
        strategy_key = strategy.strip().lower()
        run = self.store.create_run(office_id, objective, strategy=strategy_key)
        run_id = run["run_id"]
        leases = list(lease_paths or [])

        if strategy_key == "auto":
            lower = objective.lower()
            if any(k in lower for k in ("review", "verify", "double-check", "audit", "second opinion")):
                strategy_key = "qwen-then-gemini"
            elif any(k in lower for k in ("architect", "refactor", "complex", "multi-file")):
                strategy_key = "qwen-then-codex"
            else:
                strategy_key = "qwen-only"

        tasks: list[dict[str, Any]] = []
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
                prompt=f"Review Mochi's output for accuracy, risks, and missing evidence on: {objective}",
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
                title=f"Local analysis (Mochi): {objective[:50]}",
                prompt=objective,
                assigned_agent="qwen",
                mode="read-only",
            )
            t2 = self.store.create_task(
                run_id=run_id,
                office_id=office_id,
                title=f"Parallel verification (Nova): {objective[:50]}",
                prompt=f"Independently verify architecture and edge cases for: {objective}",
                assigned_agent="gemini",
                mode="read-only",
            )
            tasks.extend([t1, t2])
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}. Use: auto, qwen-only, gemini-only, codex-only, "
                "qwen-then-gemini, qwen-then-codex, parallel-team."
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
    ) -> dict[str, Any]:
        """Immediately create Run + Tasks and execute the DAG in a background worker thread."""
        run, tasks = self.plan_tasks(
            office_id=office_id,
            objective=objective,
            strategy=strategy,
            mode=mode,
            effort=effort,
            allow_high_cost=allow_high_cost,
        )
        t = threading.Thread(
            target=self.execute_run,
            kwargs={
                "office_id": office_id,
                "run_id": run["run_id"],
                "effort": effort,
                "allow_high_cost": allow_high_cost,
                "timeout_s": timeout_s,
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
    ) -> dict[str, Any]:
        """Execute a Run's Task DAG with KG packets, file leases, parallel fan-out, and office animations."""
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

        # Keep SSD Knowledge Graph fresh before waking workers
        index_office_workspace(self.store, office_id, workspace)

        all_succeeded = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="critter-worker") as pool:
            while True:
                tasks = self.store.list_tasks(office_id, run_id=run_id)
                by_id = {t["task_id"]: t for t in tasks}

                # Unlock pending tasks whose dependencies all completed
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

                # Wake only the needed agents for this wave!
                woken_names = [CREW_BY_ID[t["assigned_agent"]].creature_name for t in ready_batch if t["assigned_agent"] in CREW_BY_ID]
                self.store.set_agent_presence(
                    office_id,
                    "orchestrator",
                    state="chatting",
                    station="lounge",
                    bubble=f"Waking {', '.join(woken_names)}! Others keep napping.",
                )

                futures = [
                    pool.submit(
                        self._run_single_task,
                        office_id=office_id,
                        workspace=workspace,
                        task=task,
                        by_id=by_id,
                        effort=effort,
                        allow_high_cost=allow_high_cost,
                        timeout_s=timeout_s,
                    )
                    for task in ready_batch
                ]
                for fut in concurrent.futures.as_completed(futures):
                    ok = fut.result()
                    if not ok:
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

    def _run_single_task(
        self,
        *,
        office_id: str,
        workspace: Path,
        task: dict[str, Any],
        by_id: dict[str, dict[str, Any]],
        effort: str,
        allow_high_cost: bool,
        timeout_s: int,
    ) -> bool:
        task_id = task["task_id"]
        run_id = task["run_id"]
        agent_id = normalize_agent(task["assigned_agent"])
        creature = CREW_BY_ID[agent_id].creature_name

        # Circuit breaker check (Orca invariant)
        if task["attempts"] >= CIRCUIT_BREAKER_LIMIT:
            self.store.update_task(task_id, status="circuit_broken", error_message="Circuit breaker tripped after 3 attempts.")
            self.store.set_agent_presence(office_id, agent_id, state="blocked", bubble="Circuit breaker tripped!")
            return False

        # Conflict prevention: acquire path leases for edit tasks
        lease_paths = task["lease_paths"] if task["mode"] != "read-only" else []
        if lease_paths:
            acquired, conflicts = self.store.acquire_leases(office_id, task_id, agent_id, lease_paths)
            if not acquired:
                msg = f"Lease conflict on {', '.join(conflicts)} — waiting to avoid stomping files."
                self.store.post_message(
                    office_id=office_id, run_id=run_id, sender=agent_id, recipient="orchestrator", msg_type="escalation", subject="Lease conflict", body=msg
                )
                self.store.update_task(task_id, status="failed", error_message=msg)
                self.store.set_agent_presence(office_id, agent_id, state="sleeping", bubble="Zzz...")
                return False

        try:
            self.store.update_task(task_id, status="dispatched", increment_attempts=True)

            # Step 1: Walk to File Cabinets to pull a compact KG context packet!
            self.store.set_agent_presence(
                office_id, agent_id, state="reading_kg", station="cabinet", bubble=f"Checking KG cabinets for: {task['title'][:36]}", active_task_id=task_id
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

            # Step 2: Walk to Desk & work!
            work_state = "reviewing" if task["deps"] else "coding"
            self.store.set_agent_presence(
                office_id,
                agent_id,
                state=work_state,
                bubble=f"Working (~{kg_packet['est_tokens']} tok KG packet)...",
                active_task_id=task_id,
            )
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender=agent_id,
                recipient="all",
                msg_type="chat",
                subject=task["title"],
                body=f"{creature} picked up '{task['title']}' with {kg_packet['matched_count']} KG hits (~{kg_packet['est_tokens']} tokens).",
            )

            dispatch_id = self.store.record_dispatch_start(
                task_id=task_id, run_id=run_id, office_id=office_id, agent_id=agent_id, model="", effort=effort
            )
            result: RunResult = self.runner.execute(
                agent=agent_id,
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
                    office_id, agent_id, state="chatting", station="lounge", bubble="Done! Posting report to groupchat.", active_task_id=task_id
                )
                self.store.post_message(
                    office_id=office_id,
                    run_id=run_id,
                    sender=agent_id,
                    recipient="orchestrator",
                    msg_type="worker_done",
                    subject=f"Done: {task['title']}",
                    body=result.output[:2000],
                )
                self.store.set_agent_presence(office_id, agent_id, state="sleeping", station="nap_zone", bubble="Zzz...")
                return True

            err = result.stderr_tail or f"Exited with code {result.exit_code}"
            self.store.update_task(task_id, status="failed", error_message=err)
            self.store.post_message(
                office_id=office_id,
                run_id=run_id,
                sender=agent_id,
                recipient="orchestrator",
                msg_type="escalation",
                subject=f"Failed: {task['title']}",
                body=err[:1000],
            )
            self.store.set_agent_presence(office_id, agent_id, state="sleeping", station="nap_zone", bubble="Zzz...")
            return False
        finally:
            if lease_paths:
                self.store.release_leases(office_id, task_id)
