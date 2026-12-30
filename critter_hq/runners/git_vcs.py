"""Safe automatic Git & GitHub version control for CritterHQ (0 LLM tokens, stdlib-only).

Guarantees:
- Creates a pre-edit safety checkpoint commit (or records HEAD SHA) before edits start so rollback is always 1 command.
- After [test] and [review] pass, stages ONLY safe source/config/doc/test files and commits + pushes to GitHub.
- NEVER stages or pushes memory/cache/database/log/secret/model files or any file > 2 MB.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

MAX_COMMIT_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap — never push models/caches/bloat!

BLOCKED_DIR_PARTS = frozenset({
    ".git", ".data", "data", "cache", ".cache", "checkpoints", "memory", "memories",
    "logs", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".orca", ".qwen", ".codex", ".gemini",
    "tmp", "temp", "state", "runtime",
})

BLOCKED_EXTENSIONS = frozenset({
    ".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".sqlite-wal", ".sqlite-shm",
    ".log", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".pkl",
    ".pickle", ".parquet", ".arrow", ".zip", ".tar", ".gz", ".7z", ".rar", ".exe", ".dll",
    ".so", ".dylib", ".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx",
})


def _run_git(workspace: Path, args: list[str], *, timeout_s: int = 25) -> subprocess.CompletedProcess[str]:
    git_exe = shutil.which("git") or "git"
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    kwargs: dict[str, Any] = {
        "cwd": str(workspace),
        "env": env,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_s,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run([git_exe, *args], **kwargs)


def _run_gh(workspace: Path, args: list[str], *, timeout_s: int = 30) -> subprocess.CompletedProcess[str]:
    gh_exe = shutil.which("gh") or "gh"
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GH_PROMPT_DISABLED"] = "1"
    kwargs: dict[str, Any] = {
        "cwd": str(workspace),
        "env": env,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_s,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run([gh_exe, *args], **kwargs)


def is_temp_workspace(workspace: Path) -> bool:
    """Return True if workspace lives inside the OS temp directory (e.g. unit tests)."""
    try:
        tmp_root = Path(tempfile.gettempdir()).resolve()
        ws_res = workspace.resolve()
        return ws_res == tmp_root or tmp_root in ws_res.parents
    except OSError:
        return False


def _sanitize_repo_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or "").strip()).strip("-.")
    return slug[:80] or "critterhq-project"


_DEFAULT_GITIGNORE = """# CritterHQ safe defaults
.env
.env.*
*.db
*.db-wal
*.db-shm
*.sqlite
*.sqlite3
*.sqlite-wal
*.sqlite-shm
*.log
__pycache__/
*.pyc
.venv/
venv/
node_modules/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.cache/
dist/
build/
tmp/
temp/
.data/
data/
"""


def _ensure_default_gitignore(workspace: Path) -> None:
    gi = workspace / ".gitignore"
    if not gi.exists():
        try:
            gi.write_text(_DEFAULT_GITIGNORE, encoding="utf-8")
        except OSError:
            pass


def ensure_github_remote(
    workspace: Path,
    *,
    repo_name: str | None = None,
    private: bool = True,
    create_if_missing: bool = True,
) -> dict[str, Any]:
    """Ensure workspace has a local git repo and (optionally) a GitHub remote for version history."""
    if not shutil.which("git"):
        return {"ok": False, "is_git": False, "remote": "", "created_repo": False, "reason": "git not installed"}

    if not (workspace / ".git").exists():
        if not create_if_missing:
            return {"ok": False, "is_git": False, "remote": "", "created_repo": False, "reason": "Not a git repository"}
        init_p = _run_git(workspace, ["init", "-b", "main"])
        if init_p.returncode != 0:
            init_p = _run_git(workspace, ["init"])
        if init_p.returncode != 0:
            return {
                "ok": False,
                "is_git": False,
                "remote": "",
                "created_repo": False,
                "error": (init_p.stderr or init_p.stdout or "git init failed").strip()[:300],
            }
        _ensure_default_gitignore(workspace)

    rem_p = _run_git(workspace, ["remote"])
    remotes = [r.strip() for r in (rem_p.stdout or "").splitlines() if r.strip()]
    if remotes:
        target = "origin" if "origin" in remotes else remotes[0]
        return {"ok": True, "is_git": True, "remote": target, "created_repo": False}

    if not create_if_missing or os.environ.get("CRITTER_HQ_DISABLE_GITHUB_CREATE") == "1" or is_temp_workspace(workspace):
        return {
            "ok": True,
            "is_git": True,
            "remote": "",
            "created_repo": False,
            "reason": "No git remote configured",
        }

    if not shutil.which("gh"):
        return {
            "ok": True,
            "is_git": True,
            "remote": "",
            "created_repo": False,
            "reason": "No git remote configured and GitHub CLI (gh) is not installed",
        }

    auth_p = _run_gh(workspace, ["auth", "status"], timeout_s=15)
    if auth_p.returncode != 0:
        return {
            "ok": True,
            "is_git": True,
            "remote": "",
            "created_repo": False,
            "reason": "No git remote configured and GitHub CLI (gh) is not authenticated",
        }

    head_check = _run_git(workspace, ["rev-parse", "--verify", "HEAD"])
    if head_check.returncode != 0:
        _ensure_default_gitignore(workspace)
        dirty = _list_dirty_paths(workspace)
        safe = [p for p in dirty if is_safe_to_commit(workspace, p)[0]]
        if not safe:
            return {
                "ok": True,
                "is_git": True,
                "remote": "",
                "created_repo": False,
                "reason": "Repository has no commits or safe files to push yet",
            }
        _run_git(workspace, ["add", "--", *safe])
        st_p = _run_git(workspace, ["diff", "--cached", "--name-only"])
        if not (st_p.stdout or "").strip():
            return {
                "ok": True,
                "is_git": True,
                "remote": "",
                "created_repo": False,
                "reason": "No safe files staged for initial GitHub push",
            }
        cm_p = _run_git(workspace, ["commit", "-m", "chore(critterhq): initial commit"])
        if cm_p.returncode != 0:
            return {
                "ok": True,
                "is_git": True,
                "remote": "",
                "created_repo": False,
                "error": (cm_p.stderr or cm_p.stdout or "initial commit failed").strip()[:300],
            }

    slug = _sanitize_repo_name(repo_name or workspace.name)
    vis_flag = "--private" if private else "--public"
    gh_p = _run_gh(workspace, ["repo", "create", slug, vis_flag, "--source=.", "--remote=origin", "--push"], timeout_s=45)
    if gh_p.returncode != 0:
        return {
            "ok": True,
            "is_git": True,
            "remote": "",
            "created_repo": False,
            "error": (gh_p.stderr or gh_p.stdout or "gh repo create failed").strip()[:300],
        }
    return {
        "ok": True,
        "is_git": True,
        "remote": "origin",
        "created_repo": True,
        "repo": slug,
        "pushed_initial": True,
    }


def is_safe_to_commit(workspace: Path, rel_path: str) -> tuple[bool, str]:
    """Return (True, '') if rel_path is safe source/config/docs, else (False, reason)."""
    norm = rel_path.replace("\\", "/").strip().strip('"')
    if not norm or norm.startswith(".."):
        return False, "invalid path"
    parts = [p.lower() for p in Path(norm).parts]
    for part in parts[:-1]:
        if part in BLOCKED_DIR_PARTS:
            return False, f"blocked directory ({part})"
    fname = parts[-1]
    if fname in BLOCKED_DIR_PARTS:
        return False, f"blocked path ({fname})"
    if fname == ".env" or fname.startswith(".env.") or fname.endswith(".env"):
        return False, "secret env file"
    if any(tok in fname for tok in ("secret", "credential", "api_key", "apikey", "id_rsa")):
        return False, "potential secret filename"
    suffix = Path(fname).suffix.lower()
    if suffix in BLOCKED_EXTENSIONS or any(fname.endswith(ext) for ext in (".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm")):
        return False, f"blocked cache/binary/db extension ({suffix or fname})"

    full = workspace / norm
    if full.is_file():
        try:
            size = full.stat().st_size
            if size > MAX_COMMIT_FILE_BYTES:
                return False, f"file too large ({size // 1024} KB > 2048 KB)"
        except OSError:
            pass
    return True, ""


def _list_dirty_paths(workspace: Path) -> list[str]:
    proc = _run_git(workspace, ["status", "--porcelain", "-uall"])
    if proc.returncode != 0:
        return []
    paths: list[str] = []
    for ln in (proc.stdout or "").splitlines():
        if len(ln) < 4:
            continue
        raw = ln[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        raw = raw.strip('"')
        if raw:
            paths.append(raw)
    return paths


def _current_head(workspace: Path) -> tuple[str, str]:
    sha_p = _run_git(workspace, ["rev-parse", "--short", "HEAD"])
    br_p = _run_git(workspace, ["rev-parse", "--abbrev-ref", "HEAD"])
    sha = (sha_p.stdout or "").strip() if sha_p.returncode == 0 else ""
    br = (br_p.stdout or "").strip() if br_p.returncode == 0 else ""
    return sha, br


def create_pre_edit_checkpoint(workspace: Path, objective: str) -> dict[str, Any]:
    """Before [edit] mutates files, record HEAD SHA (and locally commit any pre-existing dirty safe code)."""
    if not shutil.which("git") or not (workspace / ".git").exists():
        return {"ok": False, "is_git": False, "reason": "Not a git repository"}

    head_sha, branch = _current_head(workspace)
    dirty = _list_dirty_paths(workspace)
    safe = [p for p in dirty if is_safe_to_commit(workspace, p)[0]]
    if not safe:
        return {"ok": True, "is_git": True, "checkpoint_created": False, "sha": head_sha, "branch": branch}

    add_p = _run_git(workspace, ["add", "--", *safe])
    if add_p.returncode != 0:
        return {"ok": False, "is_git": True, "sha": head_sha, "branch": branch, "error": (add_p.stderr or "").strip()[:200]}

    clean_obj = " ".join(objective.split())[:56]
    msg = f"chore(critterhq): pre-edit safety checkpoint before {clean_obj}"
    cm_p = _run_git(workspace, ["commit", "-m", msg])
    if cm_p.returncode != 0:
        return {"ok": True, "is_git": True, "checkpoint_created": False, "sha": head_sha, "branch": branch}

    new_sha, branch = _current_head(workspace)
    return {
        "ok": True,
        "is_git": True,
        "checkpoint_created": True,
        "sha": new_sha,
        "branch": branch,
        "files": safe,
        "rollback_cmd": f"git reset --hard {new_sha}",
    }


def auto_commit_and_push(
    workspace: Path,
    objective: str,
    run_id: str,
    *,
    push: bool = True,
    ensure_repo: bool = False,
    create_remote: bool = False,
    repo_name: str | None = None,
) -> dict[str, Any]:
    """Safely commit verified code changes (skipping cache/memory/DBs/secrets) and push to GitHub remote."""
    if not shutil.which("git"):
        return {"ok": False, "is_git": False, "committed": False, "pushed": False, "reason": "Not a git repository"}

    if not (workspace / ".git").exists():
        if not ensure_repo:
            return {"ok": False, "is_git": False, "committed": False, "pushed": False, "reason": "Not a git repository"}
        init_res = ensure_github_remote(workspace, repo_name=repo_name, create_if_missing=True)
        if not init_res.get("is_git"):
            return {
                "ok": False,
                "is_git": False,
                "committed": False,
                "pushed": False,
                "reason": init_res.get("error") or init_res.get("reason") or "Failed to initialize git repository",
            }

    dirty = _list_dirty_paths(workspace)
    safe_files: list[str] = []
    skipped: list[dict[str, str]] = []
    for rel in dirty:
        ok, why = is_safe_to_commit(workspace, rel)
        if ok:
            safe_files.append(rel)
        else:
            skipped.append({"path": rel, "reason": why})

    head_sha, branch = _current_head(workspace)
    if not safe_files:
        return {
            "ok": True,
            "is_git": True,
            "committed": False,
            "pushed": False,
            "sha": head_sha,
            "branch": branch,
            "files": [],
            "skipped": skipped,
            "reason": "No safe source changes to commit",
        }

    add_p = _run_git(workspace, ["add", "--", *safe_files])
    if add_p.returncode != 0:
        return {
            "ok": False,
            "is_git": True,
            "committed": False,
            "pushed": False,
            "error": (add_p.stderr or add_p.stdout or "git add failed").strip()[:300],
            "skipped": skipped,
        }

    # Verify something is actually staged (e.g. gitignore may have excluded it)
    st_p = _run_git(workspace, ["diff", "--cached", "--name-only"])
    staged = [ln.strip() for ln in (st_p.stdout or "").splitlines() if ln.strip()]
    if not staged:
        return {
            "ok": True,
            "is_git": True,
            "committed": False,
            "pushed": False,
            "sha": head_sha,
            "branch": branch,
            "files": [],
            "skipped": skipped,
            "reason": "All changes ignored by .gitignore",
        }

    clean_obj = " ".join(objective.split())[:68]
    commit_msg = f"feat(critterhq): {clean_obj} ({run_id})"
    cm_p = _run_git(workspace, ["commit", "-m", commit_msg])
    if cm_p.returncode != 0:
        return {
            "ok": False,
            "is_git": True,
            "committed": False,
            "pushed": False,
            "error": (cm_p.stderr or cm_p.stdout or "git commit failed").strip()[:300],
            "skipped": skipped,
        }

    new_sha, branch = _current_head(workspace)
    pushed = False
    rebased = False
    backup_branch = ""
    push_error = ""
    created_repo = False
    created_repo_name = ""
    if push:
        rem_p = _run_git(workspace, ["remote"])
        remotes = [r.strip() for r in (rem_p.stdout or "").splitlines() if r.strip()]
        if not remotes and create_remote:
            rem_res = ensure_github_remote(workspace, repo_name=repo_name, create_if_missing=True)
            if rem_res.get("remote"):
                remotes = [rem_res["remote"]]
                created_repo = bool(rem_res.get("created_repo"))
                created_repo_name = str(rem_res.get("repo") or "")
                if rem_res.get("pushed_initial"):
                    pushed = True
            elif rem_res.get("error") or rem_res.get("reason"):
                push_error = str(rem_res.get("error") or rem_res.get("reason"))[:300]
        if remotes and not pushed:
            target_remote = "origin" if "origin" in remotes else remotes[0]
            push_args = ["push", target_remote, branch] if branch and branch != "HEAD" else ["push"]
            pp = _run_git(workspace, push_args, timeout_s=30)
            if pp.returncode == 0:
                pushed = True
            else:
                first_err = (pp.stderr or pp.stdout or "git push failed").strip()
                # Self-healing non-fast-forward recovery: fetch + pull --rebase --autostash -> retry push!
                low_err = first_err.lower()
                if branch and branch != "HEAD" and any(k in low_err for k in ("rejected", "fetch first", "non-fast-forward")):
                    _run_git(workspace, ["fetch", target_remote, branch], timeout_s=25)
                    rb = _run_git(workspace, ["pull", "--rebase", "--autostash", target_remote, branch], timeout_s=30)
                    if rb.returncode == 0:
                        rebased = True
                        new_sha, branch = _current_head(workspace)
                        pp2 = _run_git(workspace, ["push", target_remote, branch], timeout_s=30)
                        if pp2.returncode == 0:
                            pushed = True
                        else:
                            push_error = (pp2.stderr or pp2.stdout or first_err).strip()[:300]
                    else:
                        # Cleanly abort conflicted rebase so the working tree is NEVER left corrupted!
                        _run_git(workspace, ["rebase", "--abort"], timeout_s=15)
                        safe_run = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_"))[:32] or new_sha
                        cand_br = f"critterhq/{safe_run}"
                        bp = _run_git(workspace, ["push", target_remote, f"HEAD:refs/heads/{cand_br}"], timeout_s=30)
                        if bp.returncode == 0:
                            pushed = True
                            backup_branch = cand_br
                        else:
                            push_error = (
                                f"Rebase conflicted (aborted safely) and backup branch push failed: "
                                f"{(bp.stderr or first_err).strip()}"
                            )[:300]
                else:
                    push_error = first_err[:300]
        elif not push_error:
            push_error = "No git remote configured"

    return {
        "ok": True,
        "is_git": True,
        "committed": True,
        "pushed": pushed,
        "rebased": rebased,
        "backup_branch": backup_branch,
        "created_repo": created_repo,
        "repo": created_repo_name,
        "push_error": push_error,
        "sha": new_sha,
        "branch": backup_branch or branch,
        "files": staged,
        "skipped": skipped,
        "rollback_cmd": f"git revert {new_sha}",
    }
