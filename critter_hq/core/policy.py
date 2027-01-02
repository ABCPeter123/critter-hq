"""Deterministic cost guardrails, crew access policy, task routing, secret redaction, and station mapping."""
from __future__ import annotations

import copy
import re
from typing import Any

from critter_hq.core.models import CREW_BY_ID, PROVIDER_DESK

DEFAULT_QWEN_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_QWEN_MODEL = "local-agent"
DEFAULT_CODEX_MODEL = "gpt-6-luna"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"

HIGH_COST_EFFORTS = frozenset({"high", "xhigh", "max", "ultra", "persistent"})
VALID_MODES = ("read-only", "edit", "full")
CIRCUIT_BREAKER_LIMIT = 3
QUOTA_EXHAUSTED_PCT = 5.0
QUOTA_LOW_PCT = 20.0
QUOTA_COOLDOWN_S = 15 * 60.0

QUOTA_ERROR_PATTERNS = (
    "quota",
    "rate limit",
    "rate_limit",
    "429",
    "too many requests",
    "usage limit",
    "limit reached",
    "hit your limit",
    "insufficient_quota",
    "out of credits",
    "credit balance",
    "exhausted",
    "exceeded your current",
)


def compute_dynamic_run_quota_cap(
    remaining_percent: float,
    resets_at_iso: str = "",
    *,
    now_epoch: float | None = None,
    window_hours: float = 5.0,
) -> float:
    """Compute a dynamic per-run 5h quota cap (percentage points) from remaining quota & time until reset.

    - Early in the window with high quota (e.g. 4.5h left, 100% remaining): ~10% cap so real edits finish cleanly.
    - Near reset (e.g. <1h left): scales up to 25% ("use it or lose it" before the 5h window resets).
    - Low quota far from reset (e.g. 4.5h left, 18% remaining): tightens down to ~3% to stretch the window.
    - <=5% remaining: returns 0.0 (exhausted).
    """
    import datetime as _dt
    import time as _time

    rem = max(0.0, min(100.0, float(remaining_percent)))
    if rem <= QUOTA_EXHAUSTED_PCT:
        return 0.0
    hours_left = window_hours * 0.5
    if resets_at_iso:
        try:
            reset_ts = _dt.datetime.fromisoformat(str(resets_at_iso).replace("Z", "+00:00")).timestamp()
            now_ts = _time.time() if now_epoch is None else now_epoch
            hours_left = max(0.1, min(window_hours, (reset_ts - now_ts) / 3600.0))
        except Exception:
            pass
    raw_cap = rem * (0.75 / max(0.55, hours_left)) * 0.90
    cap = max(5.0, min(35.0, raw_cap))
    return round(min(cap, max(1.0, rem - 2.0)), 1)


def is_quota_exhausted_error(error_text: str) -> bool:
    """Return True if a runtime CLI error indicates exhausted credits, 5h/weekly quota, or 429 rate limiting."""
    low = (error_text or "").lower()
    return any(pat in low for pat in QUOTA_ERROR_PATTERNS)


def _step_down_effort(effort: str) -> str:
    e = (effort or "low").strip().lower()
    if e in ("high", "xhigh", "max", "ultra"):
        return "medium"
    if e == "medium":
        return "low"
    return e


def evaluate_provider_quotas(
    subscription_quotas: dict[str, Any] | None,
    *,
    cooldown_until: dict[str, float] | None = None,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Classify every paid provider as healthy / low (<=20%) / exhausted (<=5% or in runtime 429 cooldown)."""
    import time as _time

    now_ts = _time.time() if now_epoch is None else now_epoch
    quotas = subscription_quotas if isinstance(subscription_quotas, dict) else {}
    cd = cooldown_until if isinstance(cooldown_until, dict) else {}

    exhausted: set[str] = set()
    low: set[str] = set()
    remaining_pct: dict[str, float | None] = {"qwen": 100.0}
    reasons: dict[str, str] = {}

    for prov in ("gemini", "codex", "claude"):
        q = quotas.get(prov) if isinstance(quotas.get(prov), dict) else {}
        min_rem: float | None = None
        if q.get("available"):
            vals: list[float] = []
            for win_key in ("five_hour", "weekly"):
                w = q.get(win_key)
                if isinstance(w, dict) and w.get("remaining_percent") is not None:
                    vals.append(float(w["remaining_percent"]))
            if vals:
                min_rem = min(vals)
        remaining_pct[prov] = min_rem

        cd_exp = float(cd.get(prov) or 0.0)
        if cd_exp > now_ts:
            # If live telemetry now clearly shows recovered quota (>10%), honor the reset immediately!
            if min_rem is not None and min_rem > 10.0:
                pass
            else:
                exhausted.add(prov)
                wait_m = max(1, int((cd_exp - now_ts + 59) // 60))
                reasons[prov] = f"runtime limit hit (cooldown ~{wait_m}m)"
                continue

        if min_rem is not None:
            if min_rem <= QUOTA_EXHAUSTED_PCT:
                exhausted.add(prov)
                reasons[prov] = f"quota critical ({min_rem:.1f}% left)"
            elif min_rem <= QUOTA_LOW_PCT:
                low.add(prov)
                reasons[prov] = f"quota low ({min_rem:.1f}% left — Quota-Saver)"

    # Deterministic mode label for all 2^3 = 8 paid-exhaustion combinations
    g_out = "gemini" in exhausted
    c_out = "codex" in exhausted
    k_out = "claude" in exhausted
    if g_out and c_out and k_out:
        mode = "all_paid_exhausted_local_only"
    elif g_out and c_out:
        mode = "survival_mochi_claude"
    elif g_out and k_out:
        mode = "codex_and_mochi"
    elif c_out and k_out:
        mode = "gemini_and_mochi"
    elif g_out:
        mode = "codex_first_no_gemini"
    elif c_out:
        mode = "gemini_first_no_codex"
    elif k_out:
        mode = "optimal_no_claude_reserve"
    else:
        mode = "optimal_all_healthy"

    return {
        "exhausted": exhausted,
        "low": low,
        "remaining_pct": remaining_pct,
        "reasons": reasons,
        "mode": mode,
    }


def choose_balanced_editor_order(
    settings: dict[str, Any],
    quota_status: dict[str, Any] | None = None,
    *,
    last_editor: str | None = None,
) -> list[str]:
    """Distribute primary edit load evenly across Gemini (Nova) and Codex (Bolt) based on live remaining quota.

    - Keeps scarce Claude strictly in reserve escalation.
    - Whichever of Codex / Gemini has >2 percentage points more remaining quota (min of 5h & weekly) leads [edit]
      and the other handles lightweight single-turn [review] so both subscriptions drain evenly.
    - When within ±2% (e.g. both near 100%) or telemetry is unavailable, alternates from `last_editor` (~50/50 split).
    """
    cfg = merge_office_settings(settings)
    provs = cfg["providers"]
    enabled = {p for p in ("gemini", "codex", "claude", "qwen") if provs.get(p, {}).get("enabled", False)}
    rem = (quota_status or {}).get("remaining_pct") or {}
    exhausted = set((quota_status or {}).get("exhausted") or ())

    gem_ok = "gemini" in enabled and "gemini" not in exhausted
    codex_ok = "codex" in enabled and "codex" not in exhausted

    order: list[str] = []
    if gem_ok and codex_ok:
        g_rem = rem.get("gemini")
        c_rem = rem.get("codex")
        if g_rem is not None and c_rem is not None and (float(c_rem) > float(g_rem) + 2.0):
            order.extend(["codex", "gemini"])
        elif g_rem is not None and c_rem is not None and (float(g_rem) > float(c_rem) + 2.0):
            order.extend(["gemini", "codex"])
        elif (last_editor or "").strip().lower() == "gemini":
            order.extend(["codex", "gemini"])
        else:
            order.extend(["gemini", "codex"])
    elif gem_ok:
        order.append("gemini")
    elif codex_ok:
        order.append("codex")

    if "qwen" in enabled:
        order.append("qwen")
    if "claude" in enabled and "claude" not in exhausted:
        order.append("claude")
    return order


def plan_quota_reroute(exhausted_paid: set[str]) -> dict[str, Any]:
    """Explicit deterministic rerouting plan for EVERY combination of {gemini, codex, claude} exhaustion."""
    ex = frozenset(p for p in exhausted_paid if p in ("gemini", "codex", "claude"))
    table: dict[frozenset[str], dict[str, Any]] = {
        frozenset(): {
            "mode": "optimal_all_healthy",
            "edit_order": ["gemini", "codex", "qwen", "claude"],
            "review_order": ["codex", "gemini", "qwen", "claude"],
            "note": "All providers healthy (Nova edit, Bolt review, Mochi Q&A/search, Sage reserve).",
        },
        frozenset({"claude"}): {
            "mode": "optimal_no_claude_reserve",
            "edit_order": ["gemini", "codex", "qwen"],
            "review_order": ["codex", "gemini", "qwen"],
            "note": "Claude exhausted — routine pipeline unaffected (Sage skipped on escalation).",
        },
        frozenset({"gemini"}): {
            "mode": "codex_first_no_gemini",
            "edit_order": ["codex", "qwen", "claude"],
            "review_order": ["qwen", "claude", "codex"],
            "note": "Gemini exhausted — auto-rerouting edits to Bolt (Codex), reviews to Mochi (or Sage reserve).",
        },
        frozenset({"codex"}): {
            "mode": "gemini_first_no_codex",
            "edit_order": ["gemini", "qwen", "claude"],
            "review_order": ["qwen", "claude", "gemini"],
            "note": "Codex exhausted — auto-rerouting reviews to Mochi (or Sage reserve), edits stay on Nova (Gemini).",
        },
        frozenset({"gemini", "claude"}): {
            "mode": "codex_and_mochi",
            "edit_order": ["codex", "qwen"],
            "review_order": ["qwen", "codex"],
            "note": "Gemini + Claude exhausted — Bolt (Codex) edits, Mochi (local free) reviews & searches.",
        },
        frozenset({"codex", "claude"}): {
            "mode": "gemini_and_mochi",
            "edit_order": ["gemini", "qwen"],
            "review_order": ["qwen", "gemini"],
            "note": "Codex + Claude exhausted — Nova (Gemini) edits, Mochi (local free) reviews & searches.",
        },
        frozenset({"gemini", "codex"}): {
            "mode": "survival_mochi_claude",
            "edit_order": ["qwen", "claude"],
            "review_order": ["claude", "qwen"],
            "note": "Gemini + Codex exhausted — Survival mode: Mochi edits first (free), Sage (Claude low) backs up & reviews.",
        },
        frozenset({"gemini", "codex", "claude"}): {
            "mode": "all_paid_exhausted_local_only",
            "edit_order": ["qwen"],
            "review_order": ["qwen"],
            "note": "All paid quotas exhausted — 100% Free Local Mode: Mochi + Pip 0-tok CI handle everything safely!",
        },
    }
    return table[ex]


def apply_quota_guards(settings: dict[str, Any], quota_status: dict[str, Any] | None) -> dict[str, Any]:
    """Return a non-mutating copy of settings with exhausted providers skipped and low providers stepped down."""
    cfg = merge_office_settings(settings)
    if not quota_status:
        return cfg
    exhausted: set[str] = set(quota_status.get("exhausted") or ())
    low: set[str] = set(quota_status.get("low") or ())

    for prov in exhausted:
        if prov in cfg["providers"]:
            cfg["providers"][prov]["enabled"] = False
    for prov in low:
        if prov in cfg["providers"] and prov not in exhausted:
            cfg["providers"][prov]["effort"] = _step_down_effort(cfg["providers"][prov]["effort"])

    # Unexhaustible anchor: if EVERY provider ends up disabled/exhausted, force free local Qwen ON so nothing crashes!
    if not any(cfg["providers"].get(p, {}).get("enabled") for p in ("qwen", "gemini", "codex", "claude")):
        cfg["providers"]["qwen"]["enabled"] = True

    # Repair routing entries pointing at exhausted providers using the 8-combination reroute matrix
    paid_exhausted = {p for p in exhausted if p in ("gemini", "codex", "claude")}
    plan = plan_quota_reroute(paid_exhausted)
    for task_type, rule in list(cfg["routing"].items()):
        r_prov = rule.get("provider")
        if r_prov in exhausted:
            order = plan["review_order"] if task_type == "review" else plan["edit_order"]
            chosen = next((p for p in order if cfg["providers"].get(p, {}).get("enabled")), "qwen")
            p_cfg = cfg["providers"][chosen]
            cfg["routing"][task_type] = {
                "provider": chosen,
                "model": p_cfg["model"],
                "effort": "local" if chosen == "qwen" else p_cfg["effort"],
            }
        elif r_prov in low:
            cfg["routing"][task_type]["effort"] = _step_down_effort(rule.get("effort") or "low")
    return cfg

TASK_TYPES = ("coding", "analysis", "review", "architecture")
PIPELINE_STAGES = ("search", "plan", "edit", "test", "review")

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "qwen": {
        "label": "Mochi (Local Qwen)",
        "cost_tier": "Free (Local GPU)",
        "models": ["local-agent"],
        "efforts": ["local"],
    },
    "codex": {
        "label": "Bolt (Codex)",
        "cost_tier": "Paid (5h rolling quota)",
        "models": ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"],
        "efforts": ["low", "medium", "high"],
    },
    "gemini": {
        "label": "Nova (Gemini / Antigravity)",
        "cost_tier": "Paid (5h rolling quota)",
        "models": ["gemini-4-hydrogen", "gemini-helium", "gemini-4-carbon", "gemini-4-neon"],
        "efforts": ["low", "medium", "high"],
    },
    "claude": {
        "label": "Sage (Claude / Antigravity)",
        "cost_tier": "Paid (5h rolling quota)",
        "models": ["claude-sonnet-5-5", "claude-opus-5-5"],
        "efforts": ["low", "medium", "high"],
    },
}

DEFAULT_OFFICE_SETTINGS: dict[str, Any] = {
    "providers": {
        "qwen": {"enabled": True, "model": DEFAULT_QWEN_MODEL, "effort": "local", "max_parallel": 1},
        "codex": {"enabled": True, "model": DEFAULT_CODEX_MODEL, "effort": "medium", "max_parallel": 2},
        "gemini": {"enabled": True, "model": DEFAULT_GEMINI_MODEL, "effort": "medium", "max_parallel": 2},
        "claude": {"enabled": True, "model": DEFAULT_CLAUDE_MODEL, "effort": "low", "max_parallel": 2},
    },
    "routing": {
        "coding": {"provider": "qwen", "model": DEFAULT_QWEN_MODEL, "effort": "local"},
        "analysis": {"provider": "gemini", "model": DEFAULT_GEMINI_MODEL, "effort": "medium"},
        "review": {"provider": "codex", "model": DEFAULT_CODEX_MODEL, "effort": "low"},
        "architecture": {"provider": "gemini", "model": DEFAULT_GEMINI_MODEL, "effort": "medium"},
    },
    "tuning": {
        "kg_packet_chars": 3400,
        "task_timeout_s": 1200,
        "allow_high_cost": False,
        "adaptive_effort": True,
        "auto_git_push": True,
        "enhance_prompts": True,
    },
    "extra_folders": [],
}

AGENT_ALIASES: dict[str, str] = {
    "qwen": "qwen",
    "qwen-code": "qwen",
    "mochi": "qwen",
    "codex": "codex",
    "bolt": "codex",
    "gemini": "gemini",
    "antigravity": "gemini",
    "agy": "gemini",
    "nova": "gemini",
    "claude": "claude",
    "sage": "claude",
    "orchestrator": "orchestrator",
    "pip": "orchestrator",
}


def normalize_agent(name: str) -> str:
    key = name.strip().lower()
    if key not in AGENT_ALIASES:
        raise ValueError(f"Unknown agent {name!r}. Valid agents: qwen, codex, gemini, claude, orchestrator.")
    return AGENT_ALIASES[key]


def merge_office_settings(saved: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge saved office settings with defaults so all keys exist deterministically."""
    merged = copy.deepcopy(DEFAULT_OFFICE_SETTINGS)
    if not isinstance(saved, dict):
        return merged
    for section in ("providers", "routing"):
        src = saved.get(section)
        if isinstance(src, dict):
            for k, val in src.items():
                if k in merged[section] and isinstance(val, dict):
                    merged[section][k].update(val)
    tuning = saved.get("tuning")
    if isinstance(tuning, dict):
        if "kg_packet_chars" in tuning:
            merged["tuning"]["kg_packet_chars"] = max(600, min(8000, int(tuning["kg_packet_chars"])))
        if "task_timeout_s" in tuning:
            merged["tuning"]["task_timeout_s"] = max(20, min(3600, int(tuning["task_timeout_s"])))
        if "allow_high_cost" in tuning:
            merged["tuning"]["allow_high_cost"] = bool(tuning["allow_high_cost"])
        if "adaptive_effort" in tuning:
            merged["tuning"]["adaptive_effort"] = bool(tuning["adaptive_effort"])
        if "auto_git_push" in tuning:
            merged["tuning"]["auto_git_push"] = bool(tuning["auto_git_push"])
        if "enhance_prompts" in tuning:
            merged["tuning"]["enhance_prompts"] = bool(tuning["enhance_prompts"])
    if isinstance(saved.get("extra_folders"), list):
        seen_f: set[str] = set()
        clean_folders: list[str] = []
        for item in saved["extra_folders"]:
            s = str(item or "").strip()
            if s and s.lower() not in seen_f:
                seen_f.add(s.lower())
                clean_folders.append(s)
        merged["extra_folders"] = clean_folders
    return merged


def validate_cost_policy(agent: str, effort: str, allow_high_cost: bool = False) -> None:
    """Block high-spend reasoning efforts on paid agents unless explicitly opted in."""
    norm = normalize_agent(agent)
    if norm in ("codex", "gemini", "claude") and effort.strip().lower() in HIGH_COST_EFFORTS and not allow_high_cost:
        raise ValueError(
            f"Effort {effort!r} for paid agent {norm!r} is blocked by cost policy. "
            "Use effort='low' (or enable 'Allow High-Cost Effort' in Monitor / Pip settings)."
        )


_MUTATION_KEYWORDS = (
    "fix", "implement", "impement", "implem", "build", "write", "add ", "create ", "patch", "edit",
    "move ", "configure", "change ", "replace ", "update ", "remove ", "delete ",
    "rename", "migrate", "install", "commit", "push", "enable ", "disable ",
    "display", "support ", "switch ", "i want ", "i need ", "make it ", "make this ", "make the ", "smarter",
    "should be able to ", "incorporate", "refactor", "redesign",
    "improve", "optimize", "speed up", "faster", "accelerate", "boost", "upgrade", "apply ",
    "finish", "complete", "continue", "retry", "resume", "do it",
    "deploy", "launch ", "start the ", "serve ", "host ", "preview ", "run the ", "boot ", "spin up",
)


_BUG_DIAGNOSIS_HINTS = (
    "mismatched", "misaligned", "not aligned", "not working", "doesn't work", "doesnt work",
    "broken", "wrong", "bug", "crash", "error", "slow", "lag", "stuck", "failing", "failed",
    "didn't work", "didnt work", "doesn't show", "doesnt show", "not receiving", "no messages",
    "why is", "why does", "why did", "what caused", "root cause", "bottleneck", "please check",
)


_PURE_QUESTION_START = re.compile(
    r"^(?:(?:hey\s+\w+[, ]+|hi[, ]+|hello[, ]+|yo[, ]+)?(?:please\s+)?"
    r"(?:(?:can|could|would)\s+you\s+(?:tell\s+me|explain|describe|summarize|list|show\s+me|give\s+me|check\s+(?:if|whether|what|how|why))\b|"
    r"(?:what|which|where|when|who|why|does|do|is|are|did|has|have)\b|"
    r"how\s+(?:do|does|is|are|can\s+i|to)\b|"
    r"(?:tell\s+me|explain|describe|summarize|list|show\s+me)\b|"
    r"(?:give|send|share|paste|get)\s+me\s+(?:the\s+|a\s+|an\s+|that\s+)?(?:full\s+|exact\s+|complete\s+)?(?:command|comamnd|cmd|url|link|script|snippet|instructions?|steps?|path|example)\b))"
)

_EXPLICIT_EDIT_CLAUSE = re.compile(
    r"\b(?:please\s+(?:fix|add|change|update|implement|impement|edit|create|remove|delete|refactor|write|patch|build|enable|disable|install|push|commit|optimize|improve)|"
    r"(?:can|could|would)\s+you\s+(?:fix|add|change|update|implement|impement|edit|create|remove|delete|refactor|write|patch|build|enable|disable|allow|permit|install|push|commit|optimize|improve)|"
    r"(?:and|also|then)\s+(?:please\s+)?(?:fix|add|change|update|implement|impement|edit|create|remove|delete|refactor|write|patch|build|enable|disable|optimize|improve)\b|"
    r"i\s+want\s+(?:you\s+to|to\s+add|to\s+change|to\s+fix|to\s+have)|"
    r"make\s+it\s+|go\s+ahead\s+and\s+)\b"
)


def _requests_mutation(text: str) -> bool:
    lower = " ".join((text or "").lower().split())
    if _PURE_QUESTION_START.match(lower) and not _EXPLICIT_EDIT_CLAUSE.search(lower):
        return False
    return (any(k in lower for k in _MUTATION_KEYWORDS) or
            bool(re.match(r"^(?:(?:hey\s+\w+[, ]+)?(?:please\s+)?(?:can|could|would)\s+you\s+|please\s+)?(?:allow|permit)\b", lower)))


_BUG_DIAGNOSIS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in _BUG_DIAGNOSIS_HINTS) + r")\b"
)


def is_bug_diagnosis_question(objective: str) -> bool:
    """Return True if a read-only question is a real bug/UI/performance diagnosis (needs Nova low, not 4B Mochi)."""
    lower = " ".join((objective or "").lower().split())
    return bool(_BUG_DIAGNOSIS_RE.search(lower))


_LOCAL_DEPLOY_RE = re.compile(
    r"\b(?:deploy(?:\s+(?:the\s+|this\s+)?app)?\s+locally|"
    r"make\s+(?:the\s+|this\s+)?app\s+deploy\s+locally|"
    r"(?:start|launch|boot|run|serve|host|preview|spin\s+up)\s+(?:the\s+|this\s+)?(?:local\s+)?(?:app|server|preview|site|frontend|ui)\b|"
    r"run\s+(?:it|the\s+app)\s+locally)\b",
    re.I,
)
_DEPLOY_WITH_CODE_CHANGE_RE = re.compile(
    r"\b(?:fix|bug|add|implement|build|create|refactor|redesign|change|update|remove|delete|write|test|polish|improve|style)\b",
    re.I,
)


def is_local_deploy_request(objective: str) -> bool:
    """Return True when the Boss is asking to launch/deploy/preview the office's app locally (without code edits)."""
    text = " ".join((objective or "").strip().split())
    if not text or len(text) > 180:
        return False
    if _PURE_QUESTION_START.match(text.lower()):
        return False
    return bool(_LOCAL_DEPLOY_RE.search(text)) and not bool(_DEPLOY_WITH_CODE_CHANGE_RE.search(text))


def is_read_only_question(objective: str) -> bool:
    """Return True if the Boss prompt is a pure question/lookup/chat rather than a file-edit request."""
    lower = " ".join(objective.lower().split())
    if not lower:
        return True
    if _requests_mutation(lower):
        return False
    return classify_task_type(lower) in ("analysis", "review")


def classify_task_type(objective: str) -> str:
    """Fast 0-token deterministic task classifier: coding | analysis | review | architecture."""
    lower = objective.lower()
    if any(k in lower for k in ("review", "verify", "audit", "double-check", "second opinion", "check pr")):
        return "review"
    if any(k in lower for k in ("architect", "design", "refactor", "system plan", "migration", "multi-file")):
        return "architecture"
    if _requests_mutation(lower):
        return "coding"
    return "analysis"


_SIMPLE_HINTS = (
    "typo", "rename ", "comment", "docstring", "label", "color", "font",
    "readme", "bullet", "css", "padding", "margin", "button",
)
_COMPLEX_HINTS = (
    "architect", "refactor", "redesign", "security", "auth", "migration", "multi-file",
    "concurrency", "deadlock", "race condition", "memory leak", "performance", "efficiency",
    "latency", "bottleneck", "slow", "root cause", "investigate", "pipeline", "orchestrat",
)


def classify_task_complexity(objective: str) -> str:
    """Classify task difficulty (0 tokens): 'simple' | 'moderate' | 'complex'."""
    text = " ".join((objective or "").strip().split())
    lower = text.lower()
    if not text:
        return "simple"
    clause_cnt = sum(1 for ch in text if ch in (".", ";", "\n")) + lower.count(" and ") + lower.count(" also ")
    if any(k in lower for k in _COMPLEX_HINTS) or len(text) >= 210 or clause_cnt >= 3:
        return "complex"
    if len(text) <= 95 and any(k in lower for k in _SIMPLE_HINTS) and clause_cnt == 0:
        return "simple"
    if len(text) <= 32 and clause_cnt == 0 and not any(k in lower for k in ("bug", "fix", "error", "crash", "fail", "valid")):
        return "simple"
    return "moderate"


def select_adaptive_model(
    provider: str,
    stage: str,
    complexity: str,
    settings: dict[str, Any],
    *,
    escalated: bool = False,
) -> str:
    """Automatically promote model tier by task difficulty when Auto-Adaptive is ON (e.g. hydrogen -> helium/neon, sol -> terra/luna)."""
    norm = normalize_agent(provider)
    cfg = merge_office_settings(settings)
    base_model = str(cfg["providers"].get(norm, {}).get("model") or "").strip()
    if norm == "qwen":
        return base_model or DEFAULT_QWEN_MODEL
    if not cfg["tuning"].get("adaptive_effort", True):
        return base_model

    st = stage.strip().lower()
    if norm == "gemini":
        if escalated:
            return "gemini-4-neon"
        if st == "review":
            return "gemini-helium" if complexity == "complex" else (base_model or DEFAULT_GEMINI_MODEL)
        if complexity in ("moderate", "complex") and st in ("edit", "plan", "architecture", "analysis"):
            return "gemini-helium"
        return base_model or DEFAULT_GEMINI_MODEL

    if norm == "codex":
        if st == "review":
            return "gpt-6-luna" if complexity == "simple" else "gpt-6.1-terra"
        if complexity == "simple" and not escalated:
            return "gpt-6.1-terra"
        return "gpt-6.2-sol"

    if norm == "claude":
        return base_model or DEFAULT_CLAUDE_MODEL

    return base_model


def select_adaptive_effort(
    provider: str,
    stage: str,
    complexity: str,
    settings: dict[str, Any],
    *,
    allow_high_cost: bool | None = None,
) -> str:
    """Choose rich, balanced effort (low / medium / high) by task complexity & stage."""
    norm = normalize_agent(provider)
    if norm == "qwen":
        return "local"
    cfg = merge_office_settings(settings)
    tuning = cfg["tuning"]
    p_eff = str(cfg["providers"].get(norm, {}).get("effort") or "medium").strip().lower()
    if not tuning.get("adaptive_effort", True):
        return p_eff

    st = stage.strip().lower()
    # Keep scarce Claude reserve at low (or medium for complex rescue)
    if norm == "claude":
        return "medium" if complexity == "complex" and st != "review" else "low"

    # Cross-model reviews: low for simple, medium for moderate/complex for deeper catch rate
    if st == "review":
        return "low" if complexity == "simple" else "medium"

    # Read-only Q&A / analysis: always rich medium effort (never blocked by high-cost guard)
    if st == "analysis":
        return "medium"

    # Edit / Plan on Nova (Gemini) or Bolt (Codex):
    # Default even simple runs to medium (+~50% reasoning depth & credit usage), complex -> high!
    if complexity == "complex":
        if allow_high_cost is False:
            return "medium"
        return "high"
    return "medium"



def _bounded_model(provider: str, model: str, allow_high_cost: bool) -> str:
    """Keep automatic routes on the project's low-cost model tiers by default."""
    if allow_high_cost:
        return model
    if provider == "codex" and model in {"gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"}:
        return "gpt-6-luna"
    if provider == "claude" and model.startswith("claude-opus"):
        return "claude-sonnet-5-5"
    return model

def resolve_route(
    settings: dict[str, Any],
    *,
    task_type: str = "coding",
    explicit_provider: str | None = None,
    model_override: str | None = None,
    effort_override: str | None = None,
    allow_high_cost: bool | None = None,
) -> dict[str, str]:
    """Deterministically resolve (provider, model, effort) honoring disabled providers and cost guardrails."""
    cfg = merge_office_settings(settings)
    providers = cfg["providers"]
    routing = cfg["routing"]
    high_ok = cfg["tuning"]["allow_high_cost"] if allow_high_cost is None else allow_high_cost

    if explicit_provider:
        prov = normalize_agent(explicit_provider)
        if not providers.get(prov, {}).get("enabled", False):
            raise ValueError(
                f"Agent '{prov}' is disabled in this office's Pip Access Rules. "
                "Enable it in the Pip tab or choose another enabled agent."
            )
        p_cfg = providers[prov]
        model = (model_override or p_cfg["model"]).strip()
        effort = (effort_override or p_cfg["effort"]).strip()
        validate_cost_policy(prov, effort, allow_high_cost=high_ok)
        return {"provider": prov, "model": model, "effort": effort, "task_type": task_type}

    rule = routing.get(task_type) or routing["coding"]
    chosen_prov = normalize_agent(rule["provider"])
    if providers.get(chosen_prov, {}).get("enabled", False):
        model = (model_override or rule.get("model") or providers[chosen_prov]["model"]).strip()
        effort = (effort_override or rule.get("effort") or providers[chosen_prov]["effort"]).strip()
        validate_cost_policy(chosen_prov, effort, allow_high_cost=high_ok)
        return {"provider": chosen_prov, "model": model, "effort": effort, "task_type": task_type}

    # Deterministic fallback across ONLY enabled providers (prefers local free Qwen -> Gemini -> Codex -> Claude reserve!)
    for fallback in ("qwen", "gemini", "codex", "claude"):
        if providers.get(fallback, {}).get("enabled", False):
            p_cfg = providers[fallback]
            model = (model_override or p_cfg["model"]).strip()
            effort = (effort_override or p_cfg["effort"]).strip()
            validate_cost_policy(fallback, effort, allow_high_cost=high_ok)
            return {"provider": fallback, "model": model, "effort": effort, "task_type": task_type}

    raise ValueError("All agents (Qwen, Codex, Gemini, Claude) are disabled in this office. Enable at least one in the Pip tab.")


def build_stage_escalation_ladder(
    stage: str,
    settings: dict[str, Any],
    *,
    mode: str = "edit",
    exclude_provider: str | None = None,
    allow_high_cost: bool | None = None,
) -> list[dict[str, Any]]:
    """Build an ordered lowest-functional-tier -> higher-tier escalation ladder for a 5-stage pipeline step.

    Token-efficiency principle:
    - `search` (high token reading): start on free local GPU (qwen), escalate to low-effort paid only on failure.
    - `edit` (applying exact blueprints): start on free local GPU (qwen), escalate to paid low -> medium only on failure.
    - `plan` (high leverage, compact input): low-effort paid planner for edit tasks (or qwen for simple/solo), escalate to alternate/medium.
    - `test` (mechanical verification): Tier 0 deterministic shell runner (0 LLM tokens).
    - `review` (git-diff only, low input): independent provider (different family from editor) at low effort, fallback to enabled crew.
    """
    cfg = merge_office_settings(settings)
    providers = cfg["providers"]
    high_ok = cfg["tuning"]["allow_high_cost"] if allow_high_cost is None else allow_high_cost
    enabled = {p for p in ("qwen", "gemini", "claude", "codex") if providers.get(p, {}).get("enabled", False)}
    if not enabled:
        return []

    st = stage.strip().lower()
    if st == "test":
        return [{"tier": 0, "provider": "orchestrator", "model": "deterministic-ci", "effort": "zero-token", "stage": "test"}]

    def _entry(tier: int, prov: str, model_ovr: str | None = None, effort_ovr: str | None = None) -> dict[str, Any] | None:
        if prov not in enabled:
            return None
        p_cfg = providers[prov]
        mod = (model_ovr or p_cfg["model"]).strip()
        mod = _bounded_model(prov, mod, bool(high_ok))
        eff = "local" if prov == "qwen" else (effort_ovr or p_cfg["effort"] or "low").strip()
        if prov in ("codex", "gemini", "claude") and eff.lower() in HIGH_COST_EFFORTS and not high_ok:
            eff = "medium"
        return {"tier": tier, "provider": prov, "model": mod, "effort": eff, "stage": st}

    raw_candidates: list[dict[str, Any] | None] = []
    if st == "search":
        raw_candidates = [
            _entry(1, "qwen"),
            _entry(2, "gemini", effort_ovr="low"),
            _entry(2, "codex", effort_ovr="low"),
            _entry(3, "claude", effort_ovr="low"),
        ]
    elif st == "plan":
        if mode == "read-only":
            raw_candidates = [
                _entry(1, "qwen"),
                _entry(2, "gemini", effort_ovr="low"),
                _entry(2, "codex", effort_ovr="low"),
                _entry(3, "claude", effort_ovr="low"),
            ]
        else:
            raw_candidates = [
                _entry(2, "gemini", effort_ovr="low"),
                _entry(2, "codex", effort_ovr="low"),
                _entry(3, "gemini", model_ovr="gemini-helium", effort_ovr="medium"),
                _entry(3, "claude", effort_ovr="low"),
                _entry(1, "qwen"),
            ]
    elif st == "edit":
        raw_candidates = [
            _entry(1, "qwen"),
            _entry(2, "gemini", effort_ovr="low"),
            _entry(2, "codex", effort_ovr="low"),
            _entry(3, "gemini", model_ovr="gemini-helium", effort_ovr="medium"),
            _entry(3, "codex", model_ovr="gpt-6.2-sol", effort_ovr="medium"),
            _entry(4, "claude", effort_ovr="low"),
        ]
    elif st == "review":
        excl = normalize_agent(exclude_provider) if exclude_provider in AGENT_ALIASES else None
        # Cost-optimal independent review: Bolt (Codex) reviews Nova (Gemini) & vice-versa;
        # Claude (Sage) is kept in reserve for escalation only!
        preferred = [p for p in ("codex", "gemini", "qwen", "claude") if p != excl]
        if excl and excl in enabled:
            preferred.append(excl)
        for idx, p in enumerate(preferred):
            raw_candidates.append(_entry(1 if p == "qwen" else (2 if idx < 2 else 3), p, effort_ovr="low"))
    else:
        raw_candidates = [
            _entry(1, "qwen"),
            _entry(2, "gemini", effort_ovr="low"),
            _entry(2, "codex", effort_ovr="low"),
            _entry(3, "claude", effort_ovr="low"),
        ]

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_candidates:
        if not item:
            continue
        key = (item["provider"], item["model"], item["effort"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def redact_secrets(text: str, secrets_to_hide: list[str]) -> str:
    redacted = text
    for secret in secrets_to_hide:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def station_for_state(agent_id: str, state: str, provider: str | None = None) -> str:
    if agent_id in CREW_BY_ID:
        profile = CREW_BY_ID[agent_id]
        desk = profile.home_desk
        is_orch = profile.is_orchestrator
    else:
        desk = PROVIDER_DESK.get((provider or "qwen").lower(), "desk_qwen")
        is_orch = False

    if state == "sleeping":
        return "boss_desk" if is_orch else "nap_zone"
    if state == "reading_kg":
        return "cabinet"
    if state in ("chatting", "waiting"):
        return "lounge"
    if state == "celebrating":
        return "whiteboard"
    if state in ("coding", "reviewing", "waking", "walking", "blocked"):
        return desk
    return desk
