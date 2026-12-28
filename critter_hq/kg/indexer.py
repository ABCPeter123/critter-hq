"""Incremental SHA-256 AST & structural codebase indexer backed by SQLite FTS5 on SSD."""
from __future__ import annotations

import ast
import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from critter_hq.store.db import CritterStore, utc_now

SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".data",
    ".qwen",
    "vendor",
    "jarvis-data",
    "jarvis-parakeet",
    "venvs",
    "models",
    "runtimes",
})

EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".ps1": "powershell",
    ".md": "markdown",
}

MAX_FILE_BYTES = 512 * 1024  # Skip huge generated bundles


@dataclass
class SymbolRec:
    name: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    docstring: str


@dataclass
class EdgeRec:
    source_symbol: str
    target_name: str
    edge_kind: str


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_python(source: str) -> tuple[list[SymbolRec], list[EdgeRec], str]:
    symbols: list[SymbolRec] = []
    edges: list[EdgeRec] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return symbols, edges, ""

    mod_doc = (ast.get_docstring(tree) or "").strip().splitlines()[0][:180] if ast.get_docstring(tree) else ""

    # Imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                edges.append(EdgeRec("", alias.name, "imports"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                edges.append(EdgeRec("", mod, "imports"))

    def collect_calls(body_node: ast.AST, qualname: str) -> None:
        seen: set[str] = set()
        for child in ast.walk(body_node):
            if isinstance(child, ast.Call):
                callee = ""
                if isinstance(child.func, ast.Name):
                    callee = child.func.id
                elif isinstance(child.func, ast.Attribute):
                    callee = child.func.attr
                if callee and callee not in seen and len(callee) > 1:
                    seen.add(callee)
                    edges.append(EdgeRec(qualname, callee, "calls"))

    def visit_scope(nodes: list[ast.stmt], prefix: str = "") -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                qn = f"{prefix}.{node.name}" if prefix else node.name
                bases = ", ".join(ast.unparse(b) for b in node.bases) if node.bases else ""
                sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
                doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:180] if ast.get_docstring(node) else ""
                symbols.append(SymbolRec(node.name, qn, "class", node.lineno, getattr(node, "end_lineno", node.lineno), sig, doc))
                for b in node.bases:
                    edges.append(EdgeRec(qn, ast.unparse(b), "inherits"))
                visit_scope(node.body, qn)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{node.name}" if prefix else node.name
                kind = "method" if prefix else "function"
                args = [a.arg for a in node.args.args]
                if node.args.vararg:
                    args.append("*" + node.args.vararg.arg)
                if node.args.kwarg:
                    args.append("**" + node.args.kwarg.arg)
                async_kw = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
                sig = f"{async_kw}def {node.name}({', '.join(args[:8])})"
                doc = (ast.get_docstring(node) or "").strip().splitlines()[0][:180] if ast.get_docstring(node) else ""
                symbols.append(SymbolRec(node.name, qn, kind, node.lineno, getattr(node, "end_lineno", node.lineno), sig, doc))
                collect_calls(node, qn)

    visit_scope(tree.body)
    return symbols, edges, mod_doc


JS_FN_RE = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)")
JS_CLASS_RE = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)")
JS_IMPORT_RE = re.compile(r"""(?:import\s+.*?\s+from\s+|require\s*\(\s*)['"]([^'"]+)['"]""")
PS_FN_RE = re.compile(r"^\s*function\s+([A-Za-z_][\w-]*)", re.IGNORECASE)
MD_HEAD_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def _extract_regex(source: str, lang: str) -> tuple[list[SymbolRec], list[EdgeRec], str]:
    symbols: list[SymbolRec] = []
    edges: list[EdgeRec] = []
    lines = source.splitlines()
    summary = ""
    for idx, line in enumerate(lines, start=1):
        if lang in ("javascript", "typescript"):
            m_fn = JS_FN_RE.match(line)
            if m_fn:
                name, args = m_fn.group(1), m_fn.group(2).strip()[:60]
                symbols.append(SymbolRec(name, name, "function", idx, idx, f"function {name}({args})", ""))
            m_cls = JS_CLASS_RE.match(line)
            if m_cls:
                name = m_cls.group(1)
                symbols.append(SymbolRec(name, name, "class", idx, idx, f"class {name}", ""))
            for imp in JS_IMPORT_RE.findall(line):
                edges.append(EdgeRec("", imp, "imports"))
        elif lang == "powershell":
            m_ps = PS_FN_RE.match(line)
            if m_ps:
                name = m_ps.group(1)
                symbols.append(SymbolRec(name, name, "function", idx, idx, f"function {name}", ""))
        elif lang == "markdown":
            m_md = MD_HEAD_RE.match(line)
            if m_md:
                heading = m_md.group(2).strip()[:120]
                if not summary:
                    summary = heading
                symbols.append(SymbolRec(heading, heading, "heading", idx, idx, line.strip()[:140], ""))
    return symbols, edges, summary


def _resolve_import_targets(office_id: str, store: CritterStore) -> None:
    """Resolve import edge target_names to actual indexed rel_paths inside this office."""
    rows = store.conn.execute("SELECT rel_path FROM kg_files WHERE office_id = ?", (office_id,)).fetchall()
    path_list = [r["rel_path"] for r in rows]
    module_to_path: dict[str, str] = {}
    stem_to_path: dict[str, str] = {}
    for rel in path_list:
        no_ext = rel.rsplit(".", 1)[0]
        dotted = no_ext.replace("/", ".")
        module_to_path[dotted] = rel
        if dotted.endswith(".__init__"):
            module_to_path[dotted[:-9]] = rel
        stem = Path(rel).stem
        stem_to_path.setdefault(stem, rel)

    edge_rows = store.conn.execute(
        "SELECT edge_id, target_name FROM kg_edges WHERE office_id = ? AND edge_kind = 'imports'",
        (office_id,),
    ).fetchall()
    updates: list[tuple[str, int]] = []
    for er in edge_rows:
        tgt = er["target_name"]
        resolved = module_to_path.get(tgt) or stem_to_path.get(tgt.split(".")[-1]) or ""
        if resolved:
            updates.append((resolved, er["edge_id"]))
    if updates:
        store.conn.executemany("UPDATE kg_edges SET target_path = ? WHERE edge_id = ?", updates)


def index_office_workspace(store: CritterStore, office_id: str, workspace_path: str | Path) -> dict[str, Any]:
    """Incrementally index a project workspace into SQLite KG on SSD (skips unchanged SHA-256 files)."""
    t0 = time.monotonic()
    root = Path(workspace_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Workspace does not exist: {root}")

    discovered: dict[str, tuple[Path, str]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".git")]
        for fn in filenames:
            ext = Path(fn).suffix.lower()
            lang = EXT_TO_LANG.get(ext)
            if not lang:
                continue
            full = Path(dirpath) / fn
            try:
                if full.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            rel = full.relative_to(root).as_posix()
            discovered[rel] = (full, lang)

    indexed = 0
    skipped = 0
    removed = 0
    now = utc_now()

    with store.lock:
        existing_rows = store.conn.execute(
            "SELECT rel_path, sha256 FROM kg_files WHERE office_id = ?", (office_id,)
        ).fetchall()
        existing = {r["rel_path"]: r["sha256"] for r in existing_rows}

        # Remove deleted files
        stale = [rel for rel in existing if rel not in discovered]
        for rel in stale:
            store.conn.execute("DELETE FROM kg_files WHERE office_id = ? AND rel_path = ?", (office_id, rel))
            store.conn.execute("DELETE FROM kg_fts WHERE office_id = ? AND rel_path = ?", (office_id, rel))
            removed += 1

        # Re-index only new/changed files
        for rel, (full, lang) in discovered.items():
            try:
                raw = full.read_bytes()
            except OSError:
                continue
            digest = _sha256_bytes(raw)
            if existing.get(rel) == digest:
                skipped += 1
                continue

            text = raw.decode("utf-8", errors="replace")
            line_count = text.count("\n") + 1
            if lang == "python":
                symbols, edges, summary = _extract_python(text)
            else:
                symbols, edges, summary = _extract_regex(text, lang)

            store.conn.execute("DELETE FROM kg_files WHERE office_id = ? AND rel_path = ?", (office_id, rel))
            store.conn.execute("DELETE FROM kg_fts WHERE office_id = ? AND rel_path = ?", (office_id, rel))
            store.conn.execute(
                """
                INSERT INTO kg_files(office_id, rel_path, sha256, language, line_count, summary, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (office_id, rel, digest, lang, line_count, summary, now),
            )
            if symbols:
                store.conn.executemany(
                    """
                    INSERT INTO kg_symbols(office_id, rel_path, name, qualname, kind, start_line, end_line, signature, docstring)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (office_id, rel, s.name, s.qualname, s.kind, s.start_line, s.end_line, s.signature, s.docstring)
                        for s in symbols
                    ],
                )
                store.conn.executemany(
                    """
                    INSERT INTO kg_fts(office_id, rel_path, symbol_name, qualname, kind, signature, docstring)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (office_id, rel, s.name, s.qualname, s.kind, s.signature, s.docstring)
                        for s in symbols
                    ],
                )
            else:
                # Index file path itself so file-only searches still hit
                store.conn.execute(
                    """
                    INSERT INTO kg_fts(office_id, rel_path, symbol_name, qualname, kind, signature, docstring)
                    VALUES (?, ?, ?, ?, 'file', '', ?)
                    """,
                    (office_id, rel, Path(rel).name, rel, summary),
                )

            if edges:
                store.conn.executemany(
                    """
                    INSERT INTO kg_edges(office_id, source_path, source_symbol, target_name, target_path, edge_kind)
                    VALUES (?, ?, ?, ?, '', ?)
                    """,
                    [(office_id, rel, e.source_symbol, e.target_name, e.edge_kind) for e in edges],
                )
            indexed += 1

        if indexed or removed:
            _resolve_import_targets(office_id, store)

        total_files = store.conn.execute("SELECT COUNT(*) FROM kg_files WHERE office_id = ?", (office_id,)).fetchone()[0]
        total_symbols = store.conn.execute("SELECT COUNT(*) FROM kg_symbols WHERE office_id = ?", (office_id,)).fetchone()[0]
        total_edges = store.conn.execute("SELECT COUNT(*) FROM kg_edges WHERE office_id = ?", (office_id,)).fetchone()[0]
        store.conn.commit()

    stats = {
        "office_id": office_id,
        "indexed": indexed,
        "skipped_unchanged": skipped,
        "removed": removed,
        "total_files": total_files,
        "total_symbols": total_symbols,
        "total_edges": total_edges,
        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
    }
    store.append_event(office_id, "kg_indexed", "orchestrator", stats)
    return stats
