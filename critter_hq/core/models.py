"""Core domain models for CritterHQ (City -> Offices -> Dynamic Critter Workers -> Tasks/KG)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

STATIONS = (
    "boss_desk",
    "desk_qwen",
    "desk_codex",
    "desk_gemini",
    "cabinet",
    "whiteboard",
    "lounge",
    "nap_zone",
    "door",
)

AGENT_STATES = (
    "sleeping",
    "waking",
    "walking",
    "reading_kg",
    "coding",
    "chatting",
    "reviewing",
    "waiting",
    "celebrating",
    "blocked",
)

ORCHESTRATOR_MODES = (
    "deterministic",  # Rule-based routing with an advisor-led edit pipeline (default)
    "llm-qwen",       # Pip asks local free Qwen to decompose complex goals into sub-agent DAGs
    "llm-gemini",     # Pip asks Gemini low-effort to decompose complex goals into sub-agent DAGs
    "llm-terra",      # Pip asks Codex (gpt-6.1-terra) low-effort to decompose complex goals into sub-agent DAGs
    "llm-luna",       # Pip asks Codex (gpt-6-luna) low-effort to decompose complex goals into sub-agent DAGs
)


@dataclass(frozen=True)
class CreatureProfile:
    agent_id: str
    creature_name: str
    species: str
    role: str
    color: str
    accent: str
    home_desk: str
    provider: str
    accessory: str = ""
    is_local: bool = False
    is_orchestrator: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CREW: tuple[CreatureProfile, ...] = (
    CreatureProfile(
        agent_id="orchestrator",
        creature_name="Pip",
        species="owl",
        role="Office Orchestrator",
        color="#f0b65a",
        accent="#fff5df",
        home_desk="boss_desk",
        provider="orchestrator",
        accessory="headset",
        is_local=True,
        is_orchestrator=True,
    ),
    CreatureProfile(
        agent_id="qwen",
        creature_name="Mochi",
        species="hamster",
        role="Scout & Q&A (Free GPU)",
        color="#f497a9",
        accent="#fff0f3",
        home_desk="desk_qwen",
        provider="qwen",
        accessory="glasses",
        is_local=True,
    ),
    CreatureProfile(
        agent_id="codex",
        creature_name="Bolt",
        species="fox",
        role="Reviewer & Fixer (Codex)",
        color="#6ec4db",
        accent="#eaf9fd",
        home_desk="desk_codex",
        provider="codex",
        accessory="scarf",
        is_local=False,
    ),
    CreatureProfile(
        agent_id="gemini",
        creature_name="Nova",
        species="bunny",
        role="Fast Editor & Mapper (Gemini)",
        color="#b592e8",
        accent="#f5edff",
        home_desk="desk_gemini",
        provider="gemini",
        accessory="star",
        is_local=False,
    ),
    CreatureProfile(
        agent_id="claude",
        creature_name="Sage",
        species="cat",
        role="Reserve Escalation (Claude)",
        color="#e29568",
        accent="#fff2e8",
        home_desk="desk_gemini",
        provider="claude",
        accessory="glasses",
        is_local=False,
    ),
)

# Distinct personalities spawned when sub-agents are created dynamically!
SUBAGENT_PERSONAS: tuple[dict[str, str], ...] = (
    {"creature_name": "Pebble", "species": "frog", "color": "#8bd3a8", "accent": "#ebf9f0", "accessory": "leaf"},
    {"creature_name": "Biscuit", "species": "shiba", "color": "#efb476", "accent": "#fff4e6", "accessory": "bandana"},
    {"creature_name": "Clover", "species": "cat", "color": "#f3a8c3", "accent": "#fff0f6", "accessory": "bell"},
    {"creature_name": "Yuzu", "species": "red_panda", "color": "#ee9b7a", "accent": "#fff1ea", "accessory": "glasses"},
    {"creature_name": "Boba", "species": "penguin", "color": "#7fb5e6", "accent": "#edf6ff", "accessory": "beanie"},
    {"creature_name": "Sprout", "species": "axolotl", "color": "#f6a5c0", "accent": "#fff0f5", "accessory": "leaf"},
    {"creature_name": "Waffle", "species": "hamster", "color": "#e9c46a", "accent": "#fef9e7", "accessory": "scarf"},
    {"creature_name": "Nori", "species": "cat", "color": "#9ca8d8", "accent": "#eef1fc", "accessory": "star"},
)

CREW_BY_ID: dict[str, CreatureProfile] = {c.agent_id: c for c in DEFAULT_CREW}

PROVIDER_DESK: dict[str, str] = {
    "qwen": "desk_qwen",
    "codex": "desk_codex",
    "gemini": "desk_gemini",
    "claude": "desk_gemini",
    "orchestrator": "boss_desk",
}


def allocate_subagent_profile(worker_id: str, provider: str, spawn_index: int, role_label: str = "") -> CreatureProfile:
    """Give each newly spawned sub-agent its own distinct name, species, color, and desk."""
    persona = SUBAGENT_PERSONAS[spawn_index % len(SUBAGENT_PERSONAS)]
    suffix = "" if spawn_index < len(SUBAGENT_PERSONAS) else f" #{(spawn_index // len(SUBAGENT_PERSONAS)) + 1}"
    desk = PROVIDER_DESK.get(provider, "desk_qwen")
    return CreatureProfile(
        agent_id=worker_id,
        creature_name=f"{persona['creature_name']}{suffix}",
        species=persona["species"],
        role=role_label or f"Sub-agent ({provider})",
        color=persona["color"],
        accent=persona["accent"],
        home_desk=desk,
        provider=provider,
        accessory=persona["accessory"],
        is_local=(provider == "qwen"),
    )


@dataclass
class Office:
    office_id: str
    name: str
    workspace_path: str
    district: str = "engineering"
    building_type: str = "office"
    description: str = ""
    orchestrator_mode: str = "deterministic"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    task_id: str
    run_id: str
    office_id: str
    title: str
    prompt: str
    assigned_agent: str
    mode: str = "read-only"
    status: str = "pending"
    deps: list[str] = field(default_factory=list)
    lease_paths: list[str] = field(default_factory=list)
    attempts: int = 0
    result_summary: str = ""
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
