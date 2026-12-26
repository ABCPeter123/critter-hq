"""Single deterministic CI entrypoint (Lauren Tan Inverse Trust Pyramid)."""
from __future__ import annotations

import py_compile
import subprocess
import sys
import time
from pathlib import Path

from check_boundaries import check_repo_boundaries

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_BUDGET_BYTES = 100 * 1024  # Enforce ultra-light UI (<100 KB total static assets!)


def check_syntax() -> None:
    files = list((REPO_ROOT / "critter_hq").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py")) + list((REPO_ROOT / "tests").rglob("*.py"))
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"[1/4] Syntax check passed ({len(files)} Python files).")


def check_ui_budget() -> None:
    ui_dir = REPO_ROOT / "ui"
    required = ["index.html", "styles.css", "app.js"]
    total = 0
    for name in required:
        p = ui_dir / name
        if not p.is_file():
            raise RuntimeError(f"Missing required UI asset: {p}")
        total += p.stat().st_size
    if total > UI_BUDGET_BYTES:
        raise RuntimeError(
            f"UI asset budget exceeded: {total} bytes > {UI_BUDGET_BYTES} bytes. "
            "FIX: Keep ui/ zero-dependency and lightweight."
        )
    print(f"[3/4] UI lightweight budget passed ({total:,} bytes / {UI_BUDGET_BYTES:,} byte limit).")


def main() -> int:
    t0 = time.monotonic()
    check_syntax()

    violations = check_repo_boundaries(REPO_ROOT)
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    print("[2/4] Architectural boundary check passed (0 violations).")

    check_ui_budget()

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(REPO_ROOT / "tests"), "-v"],
        cwd=str(REPO_ROOT),
    )
    if proc.returncode != 0:
        return proc.returncode
    print(f"[4/4] All unit + integration + live E2E runtime checks passed in {time.monotonic() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
