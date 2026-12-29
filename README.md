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
- **Advisor-led coding runs:**
  - Auto and five-stage edits run workspace search and one low-effort paid scout and a short local Qwen triage in parallel. Their findings feed the central advisor's plan, then one editor implements it, tests run, and a reviewer checks it. The advisor makes the final decision using those reports.
  - Local triage runs only when all shared Qwen slots are confirmed idle and stops after a short timeout; it never starts another server. On a substantial test failure, a short optional local hint accompanies the actual failure evidence. Scout failures are included as missing evidence, and the advisor can continue using the other search results. Edits use one worker at a time until isolated parallel writes are supported.
  - Advisor and reviewer default to enabled low-effort paid agents; the implementation worker uses an enabled lower-cost route. With two paid providers, the advisor may also perform the independent review. The advisor cannot approve a run with failed stages. Local-only strategies remain available.
  - The advisor can inspect missing evidence rather than being forced to plan from a partial packet. Review fallback avoids the editor when another provider is enabled. An approval that explicitly lists unfinished or unverified work is rejected, not presented as completed.
  - Follow-up turns carry recent user requests and Pip's final outcomes, including failed runs and error text, without importing other chats or routine crew chatter. Troubleshooting questions use an available low-effort capable provider; instructions and commands are not silently cut off at 800 characters.
  - Missing or circular task dependencies fail the run rather than marking unfinished work as complete. If the server cannot accept a prompt, the text and attachment stay in the composer for retry.
  - If the advisor falls back to the already-selected editor, the editor is not needlessly replaced by a slow local attempt. Local scouting still runs first and the later reviewer remains separate where available. Unverified requirements cannot be hidden inside an approval paragraph.
  - Test selection compares changes made during the run with the initial dirty worktree. Previously modified tests are not automatically treated as evidence for a new change, and selected-test coverage is explicitly qualified.
  - A concrete defect found by the reviewer or final advisor gets one bounded repair, a fresh test pass, and an independent recheck. Read-only reviews never trigger edits, stopping a run prevents further repair steps, and missing physical-device verification does not trigger an expensive repair loop.
  - When Codex is already paused and Gemini is the likely fallback advisor, or Gemini is already the advisor, the duplicate Gemini scout is skipped. The local scout and workspace search still run in parallel; distinct paid scouting remains available when useful.
  - The Codex quota guard checks recent session data and refreshes the account rate limit through the local Codex app server without starting an inference turn. If a current quota cannot be obtained, Codex remains paused rather than spending without a budget.
  - Coding runs leave changes in the workspace for review. They do not automatically commit or push them.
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
