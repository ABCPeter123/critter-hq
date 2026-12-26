"""Core domain models for CritterHQ (City -> Offices -> Stations -> Creatures -> Tasks/KG)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Visual stations in an Office (expandable to other City building types later).
STATIONS = (
    "boss_desk",
    "desk_qwen",
    "desk_codex",
    "desk_gemini",
    "cabinet",
    "whiteboard",
    "lounge",
    "nap_zone",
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

TASK_STATUSES = (
    "pending",
    "ready",
    "dispatched",
    "completed",
    "failed",
    "circuit_broken",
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
        color="#f4b942",
        accent="#fff3d1",
        home_desk="boss_desk",
        provider="orchestrator",
        is_local=True,
        is_orchestrator=True,
    ),
    CreatureProfile(
        agent_id="qwen",
        creature_name="Mochi",
        species="hamster",
        role="Local Coder (Free GPU)",
        color="#ff8fab",
        accent="#ffe5ec",
        home_desk="desk_qwen",
        provider="qwen",
        is_local=True,
    ),
    CreatureProfile(
        agent_id="codex",
        creature_name="Bolt",
        species="fox",
        role="Architect & Reviewer",
        color="#56cfe1",
        accent="#e0fbfc",
        home_desk="desk_codex",
        provider="codex",
        is_local=False,
    ),
    CreatureProfile(
        agent_id="gemini",
        creature_name="Nova",
        species="bunny",
        role="Independent Verifier",
        color="#b388eb",
        accent="#f3e8ff",
        home_desk="desk_gemini",
        provider="gemini",
        is_local=False,
    ),
)

CREW_BY_ID: dict[str, CreatureProfile] = {c.agent_id: c for c in DEFAULT_CREW}


@dataclass
class Office:
    office_id: str
    name: str
    workspace_path: str
    district: str = "engineering"
    building_type: str = "office"
    description: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentPresence:
    office_id: str
    agent_id: str
    state: str = "sleeping"
    station: str = "nap_zone"
    bubble: str = "Zzz..."
    active_task_id: str | None = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        profile = CREW_BY_ID.get(self.agent_id)
        data = asdict(self)
        if profile:
            data["profile"] = profile.to_dict()
        return data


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
