"""SSD-optimized SQLite WAL store for City, Offices, Dynamic Sub-Agents, Knowledge Graph, Task DAG, Leases, and Mailbox."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from critter_hq.core.models import CREW_BY_ID, DEFAULT_CREW, ORCHESTRATOR_MODES, CreatureProfile, allocate_subagent_profile
from critter_hq.core.policy import merge_office_settings, station_for_state

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
PRAGMA foreign_keys = ON;
PRAGMA cache_size = -16000;

CREATE TABLE IF NOT EXISTS offices (
    office_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    workspace_path TEXT NOT NULL UNIQUE,
    district TEXT NOT NULL DEFAULT 'engineering',
    building_type TEXT NOT NULL DEFAULT 'office',
    description TEXT NOT NULL DEFAULT '',
    orchestrator_mode TEXT NOT NULL DEFAULT 'deterministic',
    settings_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_presence (
    office_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'sleeping',
    station TEXT NOT NULL DEFAULT 'nap_zone',
    bubble TEXT NOT NULL DEFAULT 'Zzz...',
    active_task_id TEXT,
    display_name TEXT NOT NULL DEFAULT '',
    species TEXT NOT NULL DEFAULT 'hamster',
    color TEXT NOT NULL DEFAULT '#f497a9',
    accent TEXT NOT NULL DEFAULT '#fff0f3',
    provider TEXT NOT NULL DEFAULT 'qwen',
    accessory TEXT NOT NULL DEFAULT '',
    is_ephemeral INTEGER NOT NULL DEFAULT 0,
    parent_agent_id TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (office_id, agent_id),
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    office_id TEXT NOT NULL,
    thread_id TEXT NOT NULL DEFAULT 'general',
    objective TEXT NOT NULL,
    strategy TEXT NOT NULL DEFAULT 'auto',
    status TEXT NOT NULL DEFAULT 'running',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    office_id TEXT NOT NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    assigned_agent TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'read-only',
    status TEXT NOT NULL DEFAULT 'pending',
    deps_json TEXT NOT NULL DEFAULT '[]',
    lease_paths_json TEXT NOT NULL DEFAULT '[]',
    attempts INTEGER NOT NULL DEFAULT 0,
    result_summary TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dispatches (
    dispatch_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    office_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    effort TEXT NOT NULL DEFAULT 'low',
    status TEXT NOT NULL DEFAULT 'running',
    duration_s REAL NOT NULL DEFAULT 0.0,
    output_text TEXT NOT NULL DEFAULT '',
    error_text TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    finished_at TEXT,
    log_path TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS file_leases (
    office_id TEXT NOT NULL,
    path_key TEXT NOT NULL,
    holder_task_id TEXT NOT NULL,
    holder_agent TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    PRIMARY KEY (office_id, path_key),
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_threads (
    office_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    title TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    avatar_emoji TEXT NOT NULL DEFAULT '☕',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (office_id, thread_id),
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    office_id TEXT NOT NULL,
    thread_id TEXT NOT NULL DEFAULT 'general',
    run_id TEXT,
    msg_type TEXT NOT NULL DEFAULT 'chat',
    sender TEXT NOT NULL,
    recipient TEXT NOT NULL DEFAULT 'all',
    subject TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS milestones (
    milestone_id TEXT PRIMARY KEY,
    office_id TEXT NOT NULL,
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'milestone',
    status TEXT NOT NULL DEFAULT 'done',
    details TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    office_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    live_n_ctx INTEGER NOT NULL DEFAULT 0,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    file_path TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS activity_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    office_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    agent_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_office_seq ON activity_events(office_id, seq);
CREATE INDEX IF NOT EXISTS idx_tasks_run_status ON tasks(run_id, status);
CREATE INDEX IF NOT EXISTS idx_messages_office_time ON messages(office_id, created_at);

CREATE TABLE IF NOT EXISTS kg_files (
    office_id TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    language TEXT NOT NULL,
    line_count INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    indexed_at TEXT NOT NULL,
    PRIMARY KEY (office_id, rel_path),
    FOREIGN KEY (office_id) REFERENCES offices(office_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS kg_symbols (
    symbol_id INTEGER PRIMARY KEY AUTOINCREMENT,
    office_id TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    name TEXT NOT NULL,
    qualname TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    docstring TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (office_id, rel_path) REFERENCES kg_files(office_id, rel_path) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS kg_edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    office_id TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_symbol TEXT NOT NULL DEFAULT '',
    target_name TEXT NOT NULL,
    target_path TEXT NOT NULL DEFAULT '',
    edge_kind TEXT NOT NULL,
    FOREIGN KEY (office_id, source_path) REFERENCES kg_files(office_id, rel_path) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_kg_symbols_office_name ON kg_symbols(office_id, name);
CREATE INDEX IF NOT EXISTS idx_kg_symbols_office_path ON kg_symbols(office_id, rel_path);
CREATE INDEX IF NOT EXISTS idx_kg_edges_office_src ON kg_edges(office_id, source_path);
CREATE INDEX IF NOT EXISTS idx_kg_edges_office_tgt ON kg_edges(office_id, target_name);
CREATE INDEX IF NOT EXISTS idx_kg_edges_office_tpath ON kg_edges(office_id, target_path);

CREATE VIRTUAL TABLE IF NOT EXISTS kg_fts USING fts5(
    office_id UNINDEXED,
    rel_path,
    symbol_name,
    qualname,
    kind,
    signature,
    docstring,
    tokenize='porter unicode61'
);
"""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class CritterStore:
    """Thread-safe SQLite WAL store for CritterHQ state, dynamic sub-agents, and Knowledge Graph."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_existing_tables()
            self._conn.commit()

    def _migrate_existing_tables(self) -> None:
        """Safely add newer columns when opening an existing CritterHQ SQLite database."""
        office_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(offices)").fetchall()}
        if "orchestrator_mode" not in office_cols:
            self._conn.execute("ALTER TABLE offices ADD COLUMN orchestrator_mode TEXT NOT NULL DEFAULT 'deterministic'")
        if "settings_json" not in office_cols:
            self._conn.execute("ALTER TABLE offices ADD COLUMN settings_json TEXT NOT NULL DEFAULT '{}'")

        disp_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(dispatches)").fetchall()}
        if "log_path" not in disp_cols:
            self._conn.execute("ALTER TABLE dispatches ADD COLUMN log_path TEXT NOT NULL DEFAULT ''")

        run_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)").fetchall()}
        if "thread_id" not in run_cols:
            self._conn.execute("ALTER TABLE runs ADD COLUMN thread_id TEXT NOT NULL DEFAULT 'general'")

        msg_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(messages)").fetchall()}
        if "thread_id" not in msg_cols:
            self._conn.execute("ALTER TABLE messages ADD COLUMN thread_id TEXT NOT NULL DEFAULT 'general'")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_office_thread ON messages(office_id, thread_id, created_at)")

        pres_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(agent_presence)").fetchall()}
        additions = [
            ("display_name", "TEXT NOT NULL DEFAULT ''"),
            ("species", "TEXT NOT NULL DEFAULT 'hamster'"),
            ("color", "TEXT NOT NULL DEFAULT '#f497a9'"),
            ("accent", "TEXT NOT NULL DEFAULT '#fff0f3'"),
            ("provider", "TEXT NOT NULL DEFAULT 'qwen'"),
            ("accessory", "TEXT NOT NULL DEFAULT ''"),
            ("is_ephemeral", "INTEGER NOT NULL DEFAULT 0"),
            ("parent_agent_id", "TEXT"),
        ]
        for col, ddl in additions:
            if col not in pres_cols:
                self._conn.execute(f"ALTER TABLE agent_presence ADD COLUMN {col} {ddl}")

        # Backfill permanent crew metadata
        for member in DEFAULT_CREW:
            self._conn.execute(
                """
                UPDATE agent_presence
                SET display_name = ?, species = ?, color = ?, accent = ?, provider = ?, accessory = ?
                WHERE agent_id = ? AND (display_name = '' OR display_name IS NULL)
                """,
                (member.creature_name, member.species, member.color, member.accent, member.provider, member.accessory, member.agent_id),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    # --- City & Offices ---

    def register_office(
        self,
        name: str,
        workspace_path: str | Path,
        *,
        district: str = "engineering",
        building_type: str = "office",
        description: str = "",
        orchestrator_mode: str = "deterministic",
    ) -> dict[str, Any]:
        resolved = str(Path(workspace_path).resolve())
        now = utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM offices WHERE workspace_path = ?", (resolved,)
            ).fetchone()
            if row:
                office_id = row["office_id"]
                self._conn.execute(
                    "UPDATE offices SET name = ?, district = ?, building_type = ?, description = ? WHERE office_id = ?",
                    (name, district, building_type, description or row["description"], office_id),
                )
            else:
                office_id = new_id("off")
                self._conn.execute(
                    """
                    INSERT INTO offices(office_id, name, workspace_path, district, building_type, description, orchestrator_mode, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (office_id, name, resolved, district, building_type, description, orchestrator_mode, now),
                )
            for member in DEFAULT_CREW:
                default_station = "boss_desk" if member.is_orchestrator else "nap_zone"
                default_bubble = "Ready for orders!" if member.is_orchestrator else "Zzz..."
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_presence(
                        office_id, agent_id, state, station, bubble, active_task_id,
                        display_name, species, color, accent, provider, accessory, is_ephemeral, updated_at
                    )
                    VALUES (?, ?, 'sleeping', ?, ?, NULL, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        office_id, member.agent_id, default_station, default_bubble,
                        member.creature_name, member.species, member.color, member.accent,
                        member.provider, member.accessory, now,
                    ),
                )
            self._conn.commit()
            return self.get_office(office_id)  # type: ignore[return-value]

    def set_orchestrator_mode(self, office_id: str, mode: str) -> dict[str, Any]:
        if mode not in ORCHESTRATOR_MODES:
            raise ValueError(f"Invalid orchestrator_mode {mode!r}. Expected one of {ORCHESTRATOR_MODES}.")
        with self._lock:
            self._conn.execute("UPDATE offices SET orchestrator_mode = ? WHERE office_id = ?", (mode, office_id))
            self._append_event_unlocked(office_id, "orchestrator_mode", "orchestrator", {"mode": mode}, utc_now())
            self._conn.commit()
            return self.get_office(office_id)  # type: ignore[return-value]

    def list_offices(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM offices ORDER BY created_at ASC").fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                oid = item["office_id"]
                item["active_agents"] = self._conn.execute(
                    "SELECT COUNT(*) FROM agent_presence WHERE office_id = ? AND state != 'sleeping'",
                    (oid,),
                ).fetchone()[0]
                item["kg_files"] = self._conn.execute(
                    "SELECT COUNT(*) FROM kg_files WHERE office_id = ?", (oid,)
                ).fetchone()[0]
                item["kg_symbols"] = self._conn.execute(
                    "SELECT COUNT(*) FROM kg_symbols WHERE office_id = ?", (oid,)
                ).fetchone()[0]
                result.append(item)
            return result

    def get_office(self, office_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM offices WHERE office_id = ?", (office_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            raw_settings = d.pop("settings_json", "{}")
            try:
                parsed = json.loads(raw_settings) if raw_settings else {}
            except json.JSONDecodeError:
                parsed = {}
            d["settings"] = merge_office_settings(parsed)
            return d

    def get_office_settings(self, office_id: str) -> dict[str, Any]:
        office = self.get_office(office_id)
        if not office:
            raise KeyError(f"Unknown office: {office_id}")
        return office["settings"]

    def update_office_settings(self, office_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        current = self.get_office_settings(office_id)
        # Apply nested patch cleanly
        updated = merge_office_settings(current)
        for section in ("providers", "routing"):
            if isinstance(patch.get(section), dict):
                for k, val in patch[section].items():
                    if k in updated[section] and isinstance(val, dict):
                        updated[section][k].update(val)
        if isinstance(patch.get("tuning"), dict):
            updated["tuning"].update(patch["tuning"])
        if isinstance(patch.get("extra_folders"), list):
            validated: list[str] = []
            for raw_dir in patch["extra_folders"]:
                p_str = str(raw_dir or "").strip()
                if not p_str:
                    continue
                if not Path(p_str).is_dir():
                    raise ValueError(f"Folder not found: {p_str}")
                validated.append(str(Path(p_str).resolve()))
            updated["extra_folders"] = validated
        updated = merge_office_settings(updated)
        with self._lock:
            self._conn.execute(
                "UPDATE offices SET settings_json = ? WHERE office_id = ?",
                (json.dumps(updated, ensure_ascii=False), office_id),
            )
            self._append_event_unlocked(office_id, "settings_updated", "orchestrator", {"settings": updated}, utc_now())
            self._conn.commit()
            return updated

    def get_usage_summary(self, office_id: str | None = None, window_hours: int = 5) -> dict[str, Any]:
        """Compute rolling 5-hour and all-time agent dispatch & estimated token usage."""
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=window_hours)).isoformat()
        with self._lock:
            if office_id:
                rows = self._conn.execute(
                    "SELECT agent_id, model, effort, status, duration_s, LENGTH(output_text) AS out_chars, started_at FROM dispatches WHERE office_id = ?",
                    (office_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT agent_id, model, effort, status, duration_s, LENGTH(output_text) AS out_chars, started_at FROM dispatches"
                ).fetchall()

        per_agent: dict[str, dict[str, Any]] = {}
        for prov in ("qwen", "codex", "gemini", "claude"):
            per_agent[prov] = {
                "runs_5h": 0,
                "runs_total": 0,
                "succeeded": 0,
                "failed": 0,
                "est_output_tokens_5h": 0,
                "avg_duration_s": 0.0,
                "_dur_sum": 0.0,
            }
        for r in rows:
            ag = r["agent_id"]
            if ag not in per_agent:
                continue
            slot = per_agent[ag]
            slot["runs_total"] += 1
            slot["_dur_sum"] += float(r["duration_s"] or 0.0)
            if r["status"] == "succeeded":
                slot["succeeded"] += 1
            elif r["status"] == "failed":
                slot["failed"] += 1
            if (r["started_at"] or "") >= cutoff:
                slot["runs_5h"] += 1
                slot["est_output_tokens_5h"] += max(0, int(r["out_chars"] or 0) // 4)

        for slot in per_agent.values():
            tot = slot["runs_total"]
            slot["avg_duration_s"] = round(slot.pop("_dur_sum") / tot, 2) if tot else 0.0

        return {
            "window_hours": window_hours,
            "agents": per_agent,
        }

    # --- Permanent Crew & Dynamic Sub-Agent Workers ---

    def spawn_subagent(
        self,
        office_id: str,
        *,
        provider: str,
        role_label: str = "",
        parent_agent_id: str = "orchestrator",
        active_task_id: str | None = None,
        bubble: str = "Just arrived! Ready to help!",
    ) -> CreatureProfile:
        """Spawn a brand-new distinct critter person into the office for a sub-agent task."""
        worker_id = new_id("sub")
        now = utc_now()
        with self._lock:
            count = self._conn.execute(
                "SELECT COUNT(*) FROM agent_presence WHERE office_id = ? AND is_ephemeral = 1",
                (office_id,),
            ).fetchone()[0]
            profile = allocate_subagent_profile(worker_id, provider, int(count), role_label=role_label)
            self._conn.execute(
                """
                INSERT INTO agent_presence(
                    office_id, agent_id, state, station, bubble, active_task_id,
                    display_name, species, color, accent, provider, accessory, is_ephemeral, parent_agent_id, updated_at
                )
                VALUES (?, ?, 'waking', 'door', ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    office_id, worker_id, bubble[:160], active_task_id,
                    profile.creature_name, profile.species, profile.color, profile.accent,
                    profile.provider, profile.accessory, parent_agent_id, now,
                ),
            )
            self._append_event_unlocked(
                office_id,
                "worker_spawned",
                worker_id,
                {"agent_id": worker_id, "profile": profile.to_dict(), "parent_agent_id": parent_agent_id},
                now,
            )
            self._conn.commit()
            return profile

    def despawn_subagent(self, office_id: str, worker_id: str) -> None:
        """Remove a finished ephemeral sub-agent worker from the office floor."""
        now = utc_now()
        with self._lock:
            self._conn.execute(
                "DELETE FROM agent_presence WHERE office_id = ? AND agent_id = ? AND is_ephemeral = 1",
                (office_id, worker_id),
            )
            self._append_event_unlocked(office_id, "worker_despawned", worker_id, {"agent_id": worker_id}, now)
            self._conn.commit()

    def set_agent_presence(
        self,
        office_id: str,
        agent_id: str,
        *,
        state: str,
        bubble: str,
        station: str | None = None,
        active_task_id: str | None = None,
        mirror_to_chat: bool = False,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        clean_bubble = bubble[:160].strip()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM agent_presence WHERE office_id = ? AND agent_id = ?",
                (office_id, agent_id),
            ).fetchone()
            prev_bubble = (existing["bubble"] or "").strip() if existing else ""
            provider = existing["provider"] if existing else (CREW_BY_ID[agent_id].provider if agent_id in CREW_BY_ID else "qwen")
            speaker_name = (existing["display_name"] if existing and existing["display_name"] else (CREW_BY_ID[agent_id].creature_name if agent_id in CREW_BY_ID else agent_id))
            target_station = station or station_for_state(agent_id, state, provider=provider)
            if existing:
                self._conn.execute(
                    """
                    UPDATE agent_presence
                    SET state = ?, station = ?, bubble = ?, active_task_id = ?, updated_at = ?
                    WHERE office_id = ? AND agent_id = ?
                    """,
                    (state, target_station, clean_bubble, active_task_id, now, office_id, agent_id),
                )
            else:
                prof = CREW_BY_ID.get(agent_id)
                self._conn.execute(
                    """
                    INSERT INTO agent_presence(
                        office_id, agent_id, state, station, bubble, active_task_id,
                        display_name, species, color, accent, provider, accessory, is_ephemeral, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        office_id, agent_id, state, target_station, clean_bubble, active_task_id,
                        prof.creature_name if prof else agent_id,
                        prof.species if prof else "hamster",
                        prof.color if prof else "#f497a9",
                        prof.accent if prof else "#fff0f3",
                        provider,
                        prof.accessory if prof else "",
                        now,
                    ),
                )
            payload = {
                "agent_id": agent_id,
                "state": state,
                "station": target_station,
                "bubble": clean_bubble,
                "active_task_id": active_task_id,
            }
            self._append_event_unlocked(office_id, "presence", agent_id, payload, now)

            # Mirror every new non-sleeping spoken bubble straight into Lounge Group Chat!
            skip_bubbles = {"", "Zzz...", "Ready for orders!"}
            if mirror_to_chat and state != "sleeping" and clean_bubble not in skip_bubbles and clean_bubble != prev_bubble:
                msg_id = new_id("msg")
                tid = self._resolve_thread_id_unlocked(office_id, run_id, None)
                self._conn.execute(
                    """
                    INSERT INTO messages(message_id, office_id, thread_id, run_id, msg_type, sender, recipient, subject, body, created_at)
                    VALUES (?, ?, ?, ?, 'bubble', ?, 'all', '', ?, ?)
                    """,
                    (msg_id, office_id, tid, run_id, speaker_name, clean_bubble, now),
                )
                self._conn.execute(
                    "UPDATE chat_threads SET updated_at = ? WHERE office_id = ? AND thread_id = ?",
                    (now, office_id, tid),
                )
                self._append_event_unlocked(
                    office_id,
                    "message",
                    speaker_name,
                    {
                        "message_id": msg_id,
                        "office_id": office_id,
                        "thread_id": tid,
                        "run_id": run_id,
                        "msg_type": "bubble",
                        "sender": speaker_name,
                        "recipient": "all",
                        "subject": "",
                        "body": clean_bubble,
                        "created_at": now,
                    },
                    now,
                )
            self._conn.commit()
            return payload

    def get_office_presence(self, office_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_presence WHERE office_id = ? ORDER BY is_ephemeral ASC, agent_id ASC",
                (office_id,),
            ).fetchall()
            present_ids = {r["agent_id"] for r in rows}
            missing = [p for p in DEFAULT_CREW if p.agent_id not in present_ids]
            if missing:
                now = utc_now()
                for prof in missing:
                    station = "boss_desk" if prof.is_orchestrator else "nap_zone"
                    bubble = "Ready for orders!" if prof.is_orchestrator else "Zzz..."
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO agent_presence(
                            office_id, agent_id, state, station, bubble, active_task_id,
                            display_name, species, color, accent, provider, accessory, is_ephemeral, parent_agent_id, updated_at
                        )
                        VALUES (?, ?, 'sleeping', ?, ?, NULL, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
                        """,
                        (
                            office_id, prof.agent_id, station, bubble,
                            prof.creature_name, prof.species, prof.color, prof.accent,
                            prof.provider, prof.accessory, now,
                        ),
                    )
                self._conn.commit()
                rows = self._conn.execute(
                    "SELECT * FROM agent_presence WHERE office_id = ? ORDER BY is_ephemeral ASC, agent_id ASC",
                    (office_id,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                prof = CREW_BY_ID.get(d["agent_id"])
                d["profile"] = {
                    "agent_id": d["agent_id"],
                    "creature_name": d["display_name"] or (prof.creature_name if prof else d["agent_id"]),
                    "species": d["species"] or (prof.species if prof else "hamster"),
                    "role": prof.role if prof else f"Sub-agent ({d['provider']})",
                    "color": d["color"] or (prof.color if prof else "#f497a9"),
                    "accent": d["accent"] or (prof.accent if prof else "#fff0f3"),
                    "provider": d["provider"] or (prof.provider if prof else "qwen"),
                    "accessory": d["accessory"] or (prof.accessory if prof else ""),
                    "is_ephemeral": bool(d["is_ephemeral"]),
                    "is_orchestrator": bool(prof and prof.is_orchestrator),
                }
                out.append(d)
            return out

    def append_event(self, office_id: str, event_type: str, agent_id: str | None, payload: dict[str, Any]) -> int:
        now = utc_now()
        with self._lock:
            seq = self._append_event_unlocked(office_id, event_type, agent_id, payload, now)
            self._conn.commit()
            return seq

    def _append_event_unlocked(
        self, office_id: str, event_type: str, agent_id: str | None, payload: dict[str, Any], now: str
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO activity_events(office_id, event_type, agent_id, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (office_id, event_type, agent_id, json.dumps(payload, ensure_ascii=False), now),
        )
        return int(cur.lastrowid or 0)

    def list_events_since(self, office_id: str, after_seq: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, office_id, event_type, agent_id, payload_json, created_at
                FROM activity_events
                WHERE office_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (office_id, after_seq, limit),
            ).fetchall()
            return [
                {
                    "seq": r["seq"],
                    "office_id": r["office_id"],
                    "event_type": r["event_type"],
                    "agent_id": r["agent_id"],
                    "payload": json.loads(r["payload_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def latest_event_seq(self, office_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM activity_events WHERE office_id = ?", (office_id,)
            ).fetchone()
            return int(row[0]) if row else 0

    # --- Runs, Tasks, Dispatches ---

    def create_run(self, office_id: str, objective: str, strategy: str = "auto", thread_id: str = "general") -> dict[str, Any]:
        run_id = new_id("run")
        now = utc_now()
        tid = (thread_id or "general").strip() or "general"
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            self._conn.execute(
                "INSERT INTO runs(run_id, office_id, thread_id, objective, strategy, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'running', ?, ?)",
                (run_id, office_id, tid, objective, strategy, now, now),
            )
            self._append_event_unlocked(office_id, "run_created", "orchestrator", {"run_id": run_id, "thread_id": tid, "objective": objective}, now)
            self._conn.commit()
            return {"run_id": run_id, "office_id": office_id, "thread_id": tid, "objective": objective, "strategy": strategy, "status": "running", "created_at": now}

    def update_run_status(self, run_id: str, office_id: str, status: str) -> None:
        now = utc_now()
        with self._lock:
            self._conn.execute("UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?", (status, now, run_id))
            self._append_event_unlocked(office_id, "run_updated", "orchestrator", {"run_id": run_id, "status": status}, now)
            self._conn.commit()

    def create_task(
        self,
        *,
        run_id: str,
        office_id: str,
        title: str,
        prompt: str,
        assigned_agent: str,
        mode: str = "read-only",
        deps: list[str] | None = None,
        lease_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        task_id = new_id("task")
        now = utc_now()
        dep_list = list(deps or [])
        lease_list = list(lease_paths or [])
        status = "ready" if not dep_list else "pending"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks(task_id, run_id, office_id, title, prompt, assigned_agent, mode, status, deps_json, lease_paths_json, attempts, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (task_id, run_id, office_id, title, prompt, assigned_agent, mode, status, json.dumps(dep_list), json.dumps(lease_list), now, now),
            )
            self._append_event_unlocked(
                office_id, "task_created", assigned_agent, {"task_id": task_id, "run_id": run_id, "title": title, "status": status}, now
            )
            self._conn.commit()
            return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return self._decode_task(row) if row else None

    def list_tasks(self, office_id: str, run_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if run_id:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE office_id = ? AND run_id = ? ORDER BY created_at ASC LIMIT ?",
                    (office_id, run_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE office_id = ? ORDER BY created_at DESC LIMIT ?",
                    (office_id, limit),
                ).fetchall()
            return [self._decode_task(r) for r in rows]

    def _decode_task(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["deps"] = json.loads(d.pop("deps_json"))
        d["lease_paths"] = json.loads(d.pop("lease_paths_json"))
        return d

    def update_task(
        self,
        task_id: str,
        *,
        status: str | None = None,
        increment_attempts: bool = False,
        result_summary: str | None = None,
        error_message: str | None = None,
        assigned_agent: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock:
            existing = self.get_task(task_id)
            if not existing:
                raise KeyError(f"Unknown task_id: {task_id}")
            new_status = status or existing["status"]
            new_attempts = existing["attempts"] + (1 if increment_attempts else 0)
            new_result = result_summary if result_summary is not None else existing["result_summary"]
            new_error = error_message if error_message is not None else existing["error_message"]
            self._conn.execute(
                """
                UPDATE tasks SET status = ?, attempts = ?, result_summary = ?, error_message = ?, assigned_agent = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (new_status, new_attempts, new_result, new_error, assigned_agent or existing["assigned_agent"], now, task_id),
            )
            self._append_event_unlocked(
                existing["office_id"],
                "task_updated",
                assigned_agent or existing["assigned_agent"],
                {"task_id": task_id, "status": new_status, "attempts": new_attempts,
                 "assigned_agent": assigned_agent or existing["assigned_agent"]},
                now,
            )
            self._conn.commit()
            return self.get_task(task_id)  # type: ignore[return-value]

    def record_dispatch_start(
        self, *, task_id: str, run_id: str, office_id: str, agent_id: str, model: str, effort: str
    ) -> str:
        dispatch_id = new_id("dsp")
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dispatches(dispatch_id, task_id, run_id, office_id, agent_id, model, effort, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
                """,
                (dispatch_id, task_id, run_id, office_id, agent_id, model, effort, now),
            )
            self._append_event_unlocked(
                office_id,
                "dispatch_updated",
                agent_id,
                {"dispatch_id": dispatch_id, "task_id": task_id, "run_id": run_id, "status": "running"},
                now,
            )
            self._conn.commit()
            return dispatch_id

    def record_dispatch_end(
        self, *, dispatch_id: str, status: str, duration_s: float, output_text: str, error_text: str = "", log_path: str = ""
    ) -> None:
        now = utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT office_id, task_id, run_id, agent_id FROM dispatches WHERE dispatch_id = ?",
                (dispatch_id,),
            ).fetchone()
            self._conn.execute(
                """
                UPDATE dispatches
                SET status = ?, duration_s = ?, output_text = ?, error_text = ?, finished_at = ?, log_path = ?
                WHERE dispatch_id = ?
                """,
                (status, duration_s, output_text, error_text, now, log_path, dispatch_id),
            )
            if row:
                self._append_event_unlocked(
                    row["office_id"],
                    "dispatch_updated",
                    row["agent_id"],
                    {"dispatch_id": dispatch_id, "task_id": row["task_id"], "run_id": row["run_id"], "status": status},
                    now,
                )
            self._conn.commit()

    def list_dispatches(self, office_id: str, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT dispatch_id, task_id, run_id, agent_id, model, effort, status, duration_s,
                       started_at, finished_at, log_path, substr(error_text, 1, 200) AS error_preview
                FROM dispatches
                WHERE office_id = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (office_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def recover_orphaned_runs(self) -> int:
        """On clean boot, settle any stale 'running' dispatches/tasks left over from a prior server restart."""
        now = utc_now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE dispatches SET status = 'interrupted', finished_at = ?, error_text = 'Server restarted during run' WHERE status = 'running'",
                (now,),
            )
            self._conn.execute(
                "UPDATE tasks SET status = 'failed', error_message = 'Server restarted during run', updated_at = ? WHERE status = 'dispatched'",
                (now,),
            )
            self._conn.execute(
                "UPDATE runs SET status = 'failed', updated_at = ? WHERE status = 'running'",
                (now,),
            )
            self._conn.execute("DELETE FROM agent_presence WHERE is_ephemeral = 1")
            self._conn.execute(
                "UPDATE agent_presence SET state = 'sleeping', station = CASE WHEN agent_id = 'orchestrator' THEN 'boss_desk' ELSE 'nap_zone' END, bubble = CASE WHEN agent_id = 'orchestrator' THEN 'Ready for orders!' ELSE 'Zzz...' END, active_task_id = NULL, updated_at = ?",
                (now,),
            )
            self._conn.execute("DELETE FROM file_leases")
            self._conn.commit()
            return int(cur.rowcount or 0)

    # --- Conflict-Prevention File Leases ---

    def acquire_leases(self, office_id: str, task_id: str, agent_id: str, paths: list[str]) -> tuple[bool, list[str]]:
        norm_paths = sorted({p.replace("\\", "/").strip().lower() for p in paths if p.strip()})
        if not norm_paths:
            return True, []
        now = utc_now()
        with self._lock:
            conflicts: list[str] = []
            for path_key in norm_paths:
                row = self._conn.execute(
                    "SELECT holder_task_id, holder_agent FROM file_leases WHERE office_id = ? AND path_key = ?",
                    (office_id, path_key),
                ).fetchone()
                if row and row["holder_task_id"] != task_id:
                    conflicts.append(f"{path_key} (held by {row['holder_agent']}/{row['holder_task_id']})")
            if conflicts:
                return False, conflicts
            for path_key in norm_paths:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO file_leases(office_id, path_key, holder_task_id, holder_agent, acquired_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (office_id, path_key, task_id, agent_id, now),
                )
            self._conn.commit()
            return True, []

    def release_leases(self, office_id: str, task_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM file_leases WHERE office_id = ? AND holder_task_id = ?",
                (office_id, task_id),
            )
            self._conn.commit()

    def list_leases(self, office_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM file_leases WHERE office_id = ? ORDER BY path_key ASC", (office_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Group Chats (Threads) & Lightweight Per-Chat Memory ---

    def _ensure_default_thread_unlocked(self, office_id: str) -> None:
        now = utc_now()
        self._conn.execute(
            """
            INSERT OR IGNORE INTO chat_threads(office_id, thread_id, title, topic, avatar_emoji, created_at, updated_at)
            VALUES (?, 'general', 'General Lounge', 'Main project group chat', '☕', ?, ?)
            """,
            (office_id, now, now),
        )

    def _resolve_thread_id_unlocked(self, office_id: str, run_id: str | None, thread_id: str | None) -> str:
        self._ensure_default_thread_unlocked(office_id)
        if thread_id and thread_id.strip():
            return thread_id.strip()
        if run_id:
            row = self._conn.execute("SELECT thread_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row and row["thread_id"]:
                return str(row["thread_id"])
        return "general"

    def ensure_default_thread(self, office_id: str) -> dict[str, Any]:
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM chat_threads WHERE office_id = ? AND thread_id = 'general'",
                (office_id,),
            ).fetchone()
            return dict(row)

    def create_thread(
        self,
        office_id: str,
        title: str,
        *,
        topic: str = "",
        avatar_emoji: str = "💬",
    ) -> dict[str, Any]:
        clean_title = " ".join((title or "").split())[:60]
        if not clean_title:
            raise ValueError("Group chat name is required.")
        clean_topic = " ".join((topic or "").split())[:120]
        emoji = (avatar_emoji or "💬").strip()[:8] or "💬"
        tid = new_id("chat")
        now = utc_now()
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            self._conn.execute(
                """
                INSERT INTO chat_threads(office_id, thread_id, title, topic, avatar_emoji, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (office_id, tid, clean_title, clean_topic, emoji, now, now),
            )
            item = {
                "office_id": office_id,
                "thread_id": tid,
                "title": clean_title,
                "topic": clean_topic,
                "avatar_emoji": emoji,
                "created_at": now,
                "updated_at": now,
                "message_count": 0,
                "last_message_preview": "",
                "last_message_sender": "",
                "last_message_at": now,
            }
            self._append_event_unlocked(office_id, "thread_created", "boss", item, now)
            self._conn.commit()
            return item

    def delete_thread(self, office_id: str, thread_id: str) -> bool:
        tid = (thread_id or "").strip()
        if not tid or tid == "general":
            raise ValueError("Cannot delete the default General Lounge group chat.")
        now = utc_now()
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE office_id = ? AND thread_id = ?", (office_id, tid))
            cur = self._conn.execute(
                "DELETE FROM chat_threads WHERE office_id = ? AND thread_id = ?",
                (office_id, tid),
            )
            if cur.rowcount:
                self._append_event_unlocked(office_id, "thread_deleted", "boss", {"thread_id": tid}, now)
            self._conn.commit()
            return bool(cur.rowcount)

    def get_thread(self, office_id: str, thread_id: str) -> dict[str, Any] | None:
        tid = (thread_id or "general").strip() or "general"
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            row = self._conn.execute(
                "SELECT * FROM chat_threads WHERE office_id = ? AND thread_id = ?",
                (office_id, tid),
            ).fetchone()
            return dict(row) if row else None

    def list_threads(self, office_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            self._conn.commit()
            rows = self._conn.execute(
                """
                SELECT t.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.office_id = t.office_id AND m.thread_id = t.thread_id) AS message_count,
                       (SELECT m.body FROM messages m WHERE m.office_id = t.office_id AND m.thread_id = t.thread_id ORDER BY m.created_at DESC LIMIT 1) AS last_body,
                       (SELECT m.sender FROM messages m WHERE m.office_id = t.office_id AND m.thread_id = t.thread_id ORDER BY m.created_at DESC LIMIT 1) AS last_sender,
                       (SELECT m.created_at FROM messages m WHERE m.office_id = t.office_id AND m.thread_id = t.thread_id ORDER BY m.created_at DESC LIMIT 1) AS last_at,
                       (SELECT m.message_id FROM messages m WHERE m.office_id = t.office_id AND m.thread_id = t.thread_id AND m.msg_type = 'final_report' ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1) AS latest_report_id
                FROM chat_threads t
                WHERE t.office_id = ?
                ORDER BY COALESCE(last_at, t.updated_at) DESC
                """,
                (office_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                body = " ".join(str(r["last_body"] or "").replace("```", " ").split())
                out.append(
                    {
                        "office_id": r["office_id"],
                        "thread_id": r["thread_id"],
                        "title": r["title"],
                        "topic": r["topic"],
                        "avatar_emoji": r["avatar_emoji"],
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                        "message_count": int(r["message_count"] or 0),
                        "last_message_preview": (body[:92] + "…") if len(body) > 92 else body,
                        "last_message_sender": str(r["last_sender"] or ""),
                        "last_message_at": str(r["last_at"] or r["updated_at"]),
                        "latest_report_id": str(r["latest_report_id"] or ""),
                    }
                )
            return out

    def build_thread_memory(
        self,
        office_id: str,
        thread_id: str = "general",
        *,
        max_chars: int = 3000,
        max_turns: int = 8,
        exclude_run_id: str | None = None,
    ) -> str:
        """Retain recent requests and final outcomes, including failed runs, for this chat only."""
        tid = (thread_id or "general").strip() or "general"
        with self._lock:
            self._ensure_default_thread_unlocked(office_id)
            t_row = self._conn.execute(
                "SELECT title, topic FROM chat_threads WHERE office_id = ? AND thread_id = ?",
                (office_id, tid),
            ).fetchone()
            rows = self._conn.execute(
                """
                SELECT sender, recipient, msg_type, subject, body, run_id
                FROM messages
                WHERE office_id = ? AND thread_id = ?
                  AND (sender = 'Boss' OR (sender = 'Pip' AND
                       (msg_type = 'final_report' OR (msg_type = 'escalation' AND subject = 'Run Snag Report'))))
                ORDER BY created_at DESC
                LIMIT 40
                """,
                (office_id, tid),
            ).fetchall()

        picked: list[str] = []
        for r in reversed(rows):
            if exclude_run_id and r["run_id"] == exclude_run_id:
                continue
            sender = str(r["sender"] or "")
            mtype = str(r["msg_type"] or "")
            # Only user messages and final outcomes are conversation, not crew chatter.
            is_boss = sender.lower() == "boss"
            is_pip_report = sender == "Pip" and (mtype == "final_report" or
                (mtype == "escalation" and r["subject"] == "Run Snag Report"))
            raw = str(r["body"] or "").strip()
            if not (is_boss or is_pip_report):
                continue
            if not raw:
                continue
            # Preserve line breaks, commands and errors. Mark omissions instead of silently losing the end.
            compact = raw.replace("\r\n", "\n").strip()
            lim = 700 if is_boss else 1100
            if len(compact) > lim:
                compact = compact[:lim // 2] + "\n[... truncated ...]\n" + compact[-(lim // 2 - 21):]
            tag = "Boss" if is_boss else "Pip"
            picked.append(f"- {tag}: {compact}")

        if not picked:
            return ""
        picked = picked[-max_turns:]
        title = str(t_row["title"]) if t_row else tid
        topic = f" ({t_row['topic']})" if (t_row and t_row["topic"]) else ""
        header = (f"[Recent Group Chat Memory — #{title}{topic}]\n"
                  "Past replies may be wrong or outdated; verify current state.")[:max(0, max_chars - 1)]
        lines: list[str] = [header]
        total = len(header)
        for line in reversed(picked):
            available = max_chars - total - 1
            if available <= 20:
                break
            if len(line) > available:
                line = line[:available - 1] + "…"
            lines.insert(1, line)
            total += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def post_message(
        self,
        *,
        office_id: str,
        sender: str,
        body: str,
        recipient: str = "all",
        msg_type: str = "chat",
        subject: str = "",
        run_id: str | None = None,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        msg_id = new_id("msg")
        now = utc_now()
        with self._lock:
            tid = self._resolve_thread_id_unlocked(office_id, run_id, thread_id)
            self._conn.execute(
                """
                INSERT INTO messages(message_id, office_id, thread_id, run_id, msg_type, sender, recipient, subject, body, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, office_id, tid, run_id, msg_type, sender, recipient, subject, body, now),
            )
            self._conn.execute(
                "UPDATE chat_threads SET updated_at = ? WHERE office_id = ? AND thread_id = ?",
                (now, office_id, tid),
            )
            msg = {
                "message_id": msg_id,
                "office_id": office_id,
                "thread_id": tid,
                "run_id": run_id,
                "msg_type": msg_type,
                "sender": sender,
                "recipient": recipient,
                "subject": subject,
                "body": body,
                "created_at": now,
            }
            self._append_event_unlocked(office_id, "message", sender, msg, now)
            self._conn.commit()
            return msg

    def list_messages(self, office_id: str, limit: int = 40, thread_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if thread_id:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE office_id = ? AND thread_id = ? ORDER BY created_at DESC LIMIT ?",
                    (office_id, thread_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM messages WHERE office_id = ? ORDER BY created_at DESC LIMIT ?",
                    (office_id, limit),
                ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def clear_messages(self, office_id: str, thread_id: str | None = None) -> int:
        """Clear the visible Lounge Chat feed (for one thread or the whole office) while keeping SSD logs intact."""
        now = utc_now()
        with self._lock:
            if thread_id:
                cur = self._conn.execute(
                    "DELETE FROM messages WHERE office_id = ? AND thread_id = ?",
                    (office_id, thread_id),
                )
            else:
                cur = self._conn.execute("DELETE FROM messages WHERE office_id = ?", (office_id,))
            self._conn.execute(
                """
                UPDATE agent_presence
                SET bubble = CASE WHEN agent_id = 'orchestrator' THEN 'Ready for orders!' ELSE 'Zzz...' END,
                    updated_at = ?
                WHERE office_id = ? AND state = 'sleeping'
                """,
                (now, office_id),
            )
            self._append_event_unlocked(
                office_id,
                "messages_cleared",
                "boss",
                {"cleared": int(cur.rowcount or 0), "thread_id": thread_id or "all"},
                now,
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def save_checkpoint(
        self,
        *,
        office_id: str,
        run_id: str,
        task_id: str,
        agent_id: str,
        reason: str,
        live_n_ctx: int,
        estimated_tokens: int,
        file_path: str,
        summary: str = "",
    ) -> dict[str, Any]:
        cid = new_id("chk")
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO checkpoints(checkpoint_id, office_id, run_id, task_id, agent_id, reason, live_n_ctx, estimated_tokens, file_path, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, office_id, run_id, task_id, agent_id, reason, live_n_ctx, estimated_tokens, file_path, summary, now),
            )
            item = {
                "checkpoint_id": cid,
                "office_id": office_id,
                "run_id": run_id,
                "task_id": task_id,
                "agent_id": agent_id,
                "reason": reason,
                "live_n_ctx": live_n_ctx,
                "estimated_tokens": estimated_tokens,
                "file_path": file_path,
                "summary": summary,
                "created_at": now,
            }
            self._append_event_unlocked(office_id, "checkpoint_saved", agent_id, item, now)
            self._conn.commit()
            return item

    def list_checkpoints(self, office_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM checkpoints WHERE office_id = ? ORDER BY created_at DESC LIMIT ?",
                (office_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Milestones & Future Directions ---

    def add_milestone(
        self, office_id: str, title: str, *, kind: str = "milestone", status: str = "done", details: str = ""
    ) -> dict[str, Any]:
        mid = new_id("ms")
        now = utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO milestones(milestone_id, office_id, title, kind, status, details, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, office_id, title, kind, status, details, now, now),
            )
            item = {
                "milestone_id": mid,
                "office_id": office_id,
                "title": title,
                "kind": kind,
                "status": status,
                "details": details,
                "created_at": now,
                "updated_at": now,
            }
            self._append_event_unlocked(office_id, "milestone", "orchestrator", item, now)
            self._conn.commit()
            return item

    def list_milestones(self, office_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM milestones WHERE office_id = ? ORDER BY created_at DESC LIMIT ?",
                (office_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
