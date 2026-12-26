"""Deterministic cost guardrails, secret redaction, and activity-to-station mapping."""
from __future__ import annotations

from critter_hq.core.models import CREW_BY_ID, PROVIDER_DESK

DEFAULT_QWEN_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_QWEN_MODEL = "local-agent"
DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

HIGH_COST_EFFORTS = frozenset({"high", "xhigh", "max", "ultra", "persistent"})
VALID_MODES = ("read-only", "edit", "full")
CIRCUIT_BREAKER_LIMIT = 3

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
    "orchestrator": "orchestrator",
    "pip": "orchestrator",
}


def normalize_agent(name: str) -> str:
    key = name.strip().lower()
    if key not in AGENT_ALIASES:
        raise ValueError(f"Unknown agent {name!r}. Valid agents: qwen, codex, gemini, orchestrator.")
    return AGENT_ALIASES[key]


def validate_cost_policy(agent: str, effort: str, allow_high_cost: bool = False) -> None:
    """Block high-spend reasoning efforts on paid agents unless explicitly opted in."""
    norm = normalize_agent(agent)
    if norm in ("codex", "gemini") and effort.strip().lower() in HIGH_COST_EFFORTS and not allow_high_cost:
        raise ValueError(
            f"Effort {effort!r} for paid agent {norm!r} is blocked by cost policy. "
            "Use effort='low' or pass allow_high_cost=True explicitly."
        )


def redact_secrets(text: str, secrets_to_hide: list[str]) -> str:
    redacted = text
    for secret in secrets_to_hide:
        if secret and len(secret) >= 6:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def station_for_state(agent_id: str, state: str, provider: str | None = None) -> str:
    """Map an agent or dynamic sub-agent worker's activity to its visual Office station."""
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
