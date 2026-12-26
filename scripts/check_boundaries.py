"""Lauren Tan Tier-1 Architectural Boundary Enforcer for CritterHQ.

Parses every Python module under critter_hq/ and verifies strict one-way layer imports
so illegal cross-layer coupling cannot be merged.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ALLOWED_IMPORTS: dict[str, set[str]] = {
    "core": set(),
    "store": {"core"},
    "kg": {"core", "store"},
    "telemetry": {"core", "store"},
    "runners": {"core"},
    "orchestrator": {"core", "store", "kg", "runners"},
    "server": {"core", "store", "kg", "telemetry", "runners", "orchestrator"},
}


def check_repo_boundaries(repo_root: Path) -> list[str]:
    pkg_root = repo_root / "critter_hq"
    violations: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        parts = rel.split("/")
        if len(parts) < 2:
            continue
        layer = parts[0]
        if layer not in ALLOWED_IMPORTS:
            continue
        allowed = ALLOWED_IMPORTS[layer] | {layer}
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            for mod in targets:
                if mod.startswith("critter_hq."):
                    sub = mod.split(".")[1]
                    if sub in ALLOWED_IMPORTS and sub not in allowed:
                        violations.append(
                            f"BOUNDARY VIOLATION in critter_hq/{rel}:{node.lineno}: "
                            f"layer '{layer}' imported '{mod}'. Allowed critter_hq layers for '{layer}': "
                            f"{sorted(ALLOWED_IMPORTS[layer]) or ['none (stdlib only)']}. "
                            f"FIX: Move shared types into critter_hq.core or invert the dependency."
                        )
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    violations = check_repo_boundaries(root)
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    print("Architectural boundary check passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
