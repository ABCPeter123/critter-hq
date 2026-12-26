# CritterHQ 🦉🐹🦊🐰

**Cozy, ultra-light animated offices where your AI agent crew collaborates visually — built to expand from single Project Offices into a full Agent City.**

## Why CritterHQ?
- **Visual Critter Office (< 100 KB UI, ~25 MB RAM, 0 MB VRAM):** Watch your crew move around a live animated office synced to real backend state:
  - **Pip (Owl)** — Office Orchestrator at the Boss Desk (plans Task DAGs, wakes only needed agents)
  - **Mochi (Hamster)** — Local free `qwen` coder (serialized local GPU lock)
  - **Bolt (Fox)** — `codex` architect & integration reviewer (`--effort low` guardrail)
  - **Nova (Bunny)** — `gemini` (`agy`) independent verifier (`--effort low` guardrail)
  - Unneeded creatures stay curled up sleeping (`Zzz...`) on the Nap Cushions!
- **SSD-First Codebase Knowledge Graph (AST → SQLite WAL + FTS5):**
  - Incremental SHA-256 indexing skips unchanged files in milliseconds.
  - Recursive CTE blast-radius tracing and token-budgeted context packets cut LLM discovery token waste dramatically.
- **Orca-Inspired Orchestration Without TUI Limits:**
  - Run → Task DAG → Dispatch lifecycle, conflict-preventing path leases, 3-attempt circuit breaker, structured Groupchat mailbox, and 100% hands-free headless CLI runners (`qwen`, `codex exec`, `agy --print`).
- **Built for Future Expansion:**
  - City → Districts → Offices model ready for non-coding districts and 24/7 boss control (e.g., JARVIS via REST + SSE).
- **Safe Automatic Git & GitHub Version Control:**
  - CritterHQ checkpoints safe changes before editing or records the current Git HEAD. On headless CLI runs, it automatically commits edits after tests and review pass. Pushes to a configured GitHub remote are optional. Automatic staging skips cache, memory, and database files. Previously staged files can still enter the commit.
- **Lauren Tan "Inverse Trust Pyramid" CI/CD:**
  - Hard AST layer boundary enforcement (`scripts/check_boundaries.py`), UI weight budget check, unit/integration tests, and real HTTP+SSE runtime E2E verification on every push and PR.

## Quick Start (Windows)
```powershell
Set-Location E:\workspace\critter-hq
.\start_critter_hq.ps1
```
Then open **http://127.0.0.1:7860** in your browser.

## Run Full CI Locally
```powershell
$python = Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python313\python.exe'
& $python -B scripts/ci.py
```
