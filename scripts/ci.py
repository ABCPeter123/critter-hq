"""Single deterministic CI entrypoint (Lauren Tan Inverse Trust Pyramid)."""
from __future__ import annotations

import py_compile
import subprocess
import sys
import time
from pathlib import Path

from check_boundaries import check_repo_boundaries

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_CODE_BUDGET_BYTES = 250 * 1024   # Keep JS/CSS/HTML zero-dependency and lightweight!
UI_ASSET_BUDGET_BYTES = 1500 * 1024  # Keep illustrated art crisp & lightweight!


def check_syntax() -> None:
    files = list((REPO_ROOT / "critter_hq").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py")) + list((REPO_ROOT / "tests").rglob("*.py"))
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"[1/4] Syntax check passed ({len(files)} Python files).")


def check_ui_budget() -> None:
    ui_dir = REPO_ROOT / "ui"
    required_code = ["index.html", "styles.css", "app.js", "kg_view.js", "monitor_view.js", "terminal_view.js"]
    code_total = 0
    for name in required_code:
        p = ui_dir / name
        if not p.is_file():
            raise RuntimeError(f"Missing required UI asset: {p}")
        code_total += p.stat().st_size
    if code_total > UI_CODE_BUDGET_BYTES:
        raise RuntimeError(
            f"UI code budget exceeded: {code_total} bytes > {UI_CODE_BUDGET_BYTES} bytes. "
            "FIX: Keep ui/ zero-dependency and lightweight."
        )
    bg = ui_dir / "assets" / "office-bg.jpg"
    if not bg.is_file():
        raise RuntimeError(f"Missing required cozy office art asset: {bg}")
    asset_total = sum(p.stat().st_size for p in (ui_dir / "assets").rglob("*") if p.is_file())
    if asset_total > UI_ASSET_BUDGET_BYTES:
        raise RuntimeError(f"UI art budget exceeded: {asset_total} bytes > {UI_ASSET_BUDGET_BYTES} bytes.")
    print(
        f"[3/4] UI lightweight budget passed (code: {code_total:,} / {UI_CODE_BUDGET_BYTES:,} B; "
        f"art: {asset_total:,} / {UI_ASSET_BUDGET_BYTES:,} B)."
    )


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
