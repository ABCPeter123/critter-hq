# CritterHQ Agent Instructions

This repository follows Lauren Tan's **Inverse Trust Pyramid**: enforce invariants in code, boundary checks, and tests — not prose.

## Hard Invariants (Verified by `python -B scripts/ci.py`)
1. **Strict layer boundaries (`scripts/check_boundaries.py`):**
   - `critter_hq.core` → stdlib only
   - `critter_hq.store` → `core`
   - `critter_hq.kg` → `core`, `store`
   - `critter_hq.runners` → `core`
   - `critter_hq.orchestrator` → `core`, `store`, `kg`, `runners`
   - `critter_hq.server` → any `critter_hq` layer
   - `ui/` → zero-dependency static HTML/CSS/JS under 100 KB total.
2. **Every repeated mistake becomes a deterministic test or lint check.**
3. **SSD-first & lightweight:** Keep zero external runtime dependencies, no Electron, no heavy DB daemons. Use SQLite WAL + FTS5.
4. **Cost guardrails:** Local Qwen (`Mochi`) first; paid agents (`Bolt`/`Codex`, `Nova`/`Gemini`) default to `--effort low` and read-only review unless explicitly overridden.

## Required Verification Before Any Commit or PR
```powershell
$python = Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python313\python.exe'
& $python -B scripts/ci.py
```
