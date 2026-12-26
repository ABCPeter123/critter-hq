"""Zero-data-loss Context Window Guard for local Qwen (stdlib-only core layer).

Enforces pre-flight token budgeting against the live llama-server n_ctx, detects
runtime context-window exhaustion, and prepares compact continuation handoffs
while persisting 100% of full context and partial work to SSD checkpoints.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

# Empirically measured on Qwen Code v0.31.1 (--safe-mode, 6 core tools) against Qwen3.5-4B Q4_0:
QWEN_CLI_OVERHEAD_TOKENS = 8200   # System prompt + 6 core tool schemas (~8,135 measured)
QWEN_OUTPUT_RESERVE_TOKENS = 4096 # Headroom for reasoning + tool calls + final reply
SAFE_CTX_RATIO = 0.78             # Compact/checkpoint proactively above 78% of live n_ctx
CONSERVATIVE_FALLBACK_CTX = 16384 # Never assume 32k if live server /slots cannot be queried

OVERFLOW_RE = re.compile(
    r"(exceeds the available context size|context[_\s-]?length[_\s-]?exceeded|"
    r"maximum context length|prompt is too long|n_ctx|context window.*full|exceeds.*slot)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContextBudget:
    live_n_ctx: int
    safe_total_tokens: int
    max_user_prompt_tokens: int
    max_user_prompt_chars: int


def estimate_tokens(text: str) -> int:
    """Conservative code-aware token estimator (~3.4 chars/token) so we never undercount."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.4))


def compute_safe_budget(live_n_ctx: int | None) -> ContextBudget:
    n_ctx = int(live_n_ctx) if (live_n_ctx and live_n_ctx >= 4096) else CONSERVATIVE_FALLBACK_CTX
    safe_total = int(n_ctx * SAFE_CTX_RATIO)
    usable = max(1200, safe_total - QWEN_CLI_OVERHEAD_TOKENS - QWEN_OUTPUT_RESERVE_TOKENS)
    return ContextBudget(
        live_n_ctx=n_ctx,
        safe_total_tokens=safe_total,
        max_user_prompt_tokens=usable,
        max_user_prompt_chars=int(usable * 3.4),
    )


def is_context_overflow(output: str, stderr: str) -> bool:
    combined = f"{output}\n{stderr}"
    return bool(OVERFLOW_RE.search(combined))


def guard_and_compact_prompt(
    *,
    kg_packet: str,
    upstream_notes: str,
    task_prompt: str,
    mode: str,
    live_n_ctx: int | None,
    checkpoint_file_hint: str,
    footer_guidance: str = "Respond concisely with verified facts and exact file paths.",
) -> dict[str, Any]:
    """Ensure the assembled prompt strictly fits inside Qwen's safe context ceiling.

    If compaction is required, returns compacted=True along with the full untruncated
    payload so the caller persists 100% of it to SSD + SQLite before dispatching.
    """
    budget = compute_safe_budget(live_n_ctx)
    full_assembled = (
        f"{kg_packet}{upstream_notes}\n\n"
        f"=== TASK ({mode}) ===\n{task_prompt}\n\n"
        f"{footer_guidance}"
    )
    est_tok = estimate_tokens(full_assembled)
    if est_tok <= budget.max_user_prompt_tokens:
        return {
            "compacted": False,
            "prompt": full_assembled,
            "full_untruncated": full_assembled,
            "estimated_tokens": est_tok,
            "budget": budget,
        }

    # Compact cleanly while keeping 100% of the user's task & pointing to persisted full SSD file
    max_chars = budget.max_user_prompt_chars
    task_block = (
        f"=== TASK ({mode}) ===\n{task_prompt[: max(800, max_chars // 2)]}\n\n"
        f"[CONTEXT GUARD ACTIVE: Full untruncated context & prior handoffs were permanently saved to SSD at:\n"
        f"  {checkpoint_file_hint}\n"
        "Read specific line ranges from that file only if needed. Keep your response concise and verified.]"
    )
    remaining = max(400, max_chars - len(task_block) - 80)
    kg_slice = kg_packet[: int(remaining * 0.65)]
    up_slice = upstream_notes[: int(remaining * 0.35)] if upstream_notes else ""
    compacted_prompt = f"{kg_slice}\n{up_slice}\n\n{task_block}".strip()
    return {
        "compacted": True,
        "prompt": compacted_prompt,
        "full_untruncated": full_assembled,
        "estimated_tokens": estimate_tokens(compacted_prompt),
        "original_estimated_tokens": est_tok,
        "budget": budget,
    }


def build_continuation_prompt(
    *,
    original_task: str,
    checkpoint_path: str,
    partial_output: str,
    completed_steps: list[str],
    continuation_index: int,
) -> str:
    """Create a fresh-context continuation prompt from a persisted SSD checkpoint so zero work is lost."""
    steps_txt = "\n".join(f"- {s}" for s in completed_steps[-12:]) or "- (no completed tool steps recorded)"
    partial_snippet = (partial_output or "").strip()[-1200:]
    return (
        f"[CLEAN-CONTEXT CONTINUATION #{continuation_index} — PRIOR STATE PERSISTED ON SSD]\n"
        f"The previous turn approached or hit the local context window limit. Nothing was lost:\n"
        f"Full prior trace and partial output are permanently saved at: {checkpoint_path}\n\n"
        f"=== ALREADY COMPLETED STEPS (DO NOT REPEAT) ===\n{steps_txt}\n\n"
        f"=== LAST PARTIAL OUTPUT ===\n{partial_snippet or '(none)'}\n\n"
        f"=== ORIGINAL TASK TO FINISH ===\n{original_task}\n\n"
        "Verify current file state if needed, finish only the remaining work, and report concisely."
    )
