"""Fast SQLite FTS5 + Recursive CTE Knowledge Graph queries and token-budgeted context packets."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from critter_hq.store.db import CritterStore

STOPWORDS = frozenset({
    "to", "in", "on", "of", "is", "be", "do", "my", "we", "it", "or", "as", "at", "by", "an",
    "so", "up", "no", "if", "us", "he", "me", "am", "are", "was", "has", "had", "not", "all",
    "any", "out", "now", "our", "you", "your", "the", "and", "for", "with", "that", "this",
    "from", "into", "about", "what", "where", "when", "how", "why", "can", "could", "should",
    "would", "please", "make", "fix", "add", "update", "check", "find", "show", "read", "run",
    "using", "use", "files", "file", "code", "want", "see", "need", "just", "also", "more",
    "some", "like", "them", "they", "their", "there", "here", "very", "much", "hte", "teh",
    "get", "set", "amount", "thing", "things", "display",
})


def _fts_query_terms(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
    seen: set[str] = set()
    filtered: list[str] = []
    for t in tokens:
        if t in STOPWORDS or t in seen or len(t) < 3:
            continue
        seen.add(t)
        filtered.append(t)
    if not filtered:
        filtered = [t for t in tokens if t not in STOPWORDS]
    chosen = filtered[:10] or tokens[:6]
    if not chosen:
        return ""
    return " OR ".join(f'"{t}"*' for t in chosen)


def search_symbols(store: CritterStore, office_id: str, query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search symbols/files via SQLite FTS5 with BM25 ranking."""
    fts_expr = _fts_query_terms(query)
    if not fts_expr:
        return []
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT f.rel_path, f.symbol_name, f.qualname, f.kind, f.signature, f.docstring,
                   COALESCE(s.start_line, 1) AS start_line, COALESCE(s.end_line, 1) AS end_line,
                   bm25(kg_fts) AS rank
            FROM kg_fts AS f
            LEFT JOIN kg_symbols AS s
              ON s.office_id = f.office_id AND s.rel_path = f.rel_path AND s.qualname = f.qualname
            WHERE f.office_id = ? AND kg_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?
            """,
            (office_id, fts_expr, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def trace_callers(store: CritterStore, office_id: str, symbol_name: str, limit: int = 15) -> list[dict[str, Any]]:
    """Return functions/files calling the given symbol name."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT DISTINCT source_path, source_symbol, target_name
            FROM kg_edges
            WHERE office_id = ? AND edge_kind = 'calls' AND target_name = ?
            LIMIT ?
            """,
            (office_id, symbol_name, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def get_blast_radius(store: CritterStore, office_id: str, rel_path: str, max_depth: int = 2) -> list[dict[str, Any]]:
    """Recursive CTE tracing multi-hop reverse-import dependents (who breaks if rel_path changes)."""
    with store.lock:
        rows = store.conn.execute(
            """
            WITH RECURSIVE impacted(path, depth) AS (
                SELECT ?, 0
                UNION
                SELECT e.source_path, i.depth + 1
                FROM kg_edges e
                JOIN impacted i ON e.target_path = i.path
                WHERE e.office_id = ? AND e.edge_kind = 'imports' AND i.depth < ?
            )
            SELECT path, MIN(depth) AS depth
            FROM impacted
            WHERE depth > 0
            GROUP BY path
            ORDER BY depth ASC, path ASC
            """,
            (rel_path, office_id, max_depth),
        ).fetchall()
        return [dict(r) for r in rows]


def get_graph_overview(store: CritterStore, office_id: str, limit: int = 40) -> dict[str, Any]:
    """Return compact graph stats + top connected files for the Office File Cabinet UI."""
    with store.lock:
        files = store.conn.execute("SELECT COUNT(*) FROM kg_files WHERE office_id = ?", (office_id,)).fetchone()[0]
        symbols = store.conn.execute("SELECT COUNT(*) FROM kg_symbols WHERE office_id = ?", (office_id,)).fetchone()[0]
        edges = store.conn.execute("SELECT COUNT(*) FROM kg_edges WHERE office_id = ?", (office_id,)).fetchone()[0]
        top_files = store.conn.execute(
            """
            SELECT f.rel_path, f.language, f.line_count, f.summary,
                   (SELECT COUNT(*) FROM kg_symbols s WHERE s.office_id = f.office_id AND s.rel_path = f.rel_path) AS symbol_count,
                   (SELECT COUNT(*) FROM kg_edges e WHERE e.office_id = f.office_id AND e.target_path = f.rel_path) AS inbound_refs
            FROM kg_files f
            WHERE f.office_id = ?
            ORDER BY inbound_refs DESC, symbol_count DESC, f.rel_path ASC
            LIMIT ?
            """,
            (office_id, limit),
        ).fetchall()
        return {
            "total_files": files,
            "total_symbols": symbols,
            "total_edges": edges,
            "top_files": [dict(r) for r in top_files],
        }


def get_visual_graph(store: CritterStore, office_id: str, max_nodes: int = 70) -> dict[str, Any]:
    """Return file nodes, top symbols per file, and resolved import edges for the visual KG explorer."""
    with store.lock:
        file_rows = store.conn.execute(
            """
            SELECT f.rel_path, f.language, f.line_count, f.summary,
                   (SELECT COUNT(*) FROM kg_symbols s WHERE s.office_id = f.office_id AND s.rel_path = f.rel_path) AS symbol_count,
                   (SELECT COUNT(*) FROM kg_edges e WHERE e.office_id = f.office_id AND e.target_path = f.rel_path) AS inbound_refs,
                   (SELECT COUNT(*) FROM kg_edges e WHERE e.office_id = f.office_id AND e.source_path = f.rel_path AND e.target_path != '') AS outbound_refs
            FROM kg_files f
            WHERE f.office_id = ?
            ORDER BY (inbound_refs * 3 + outbound_refs + symbol_count) DESC, f.rel_path ASC
            LIMIT ?
            """,
            (office_id, max_nodes),
        ).fetchall()

        node_ids = {r["rel_path"] for r in file_rows}
        nodes: list[dict[str, Any]] = []
        for r in file_rows:
            rel = r["rel_path"]
            parts = rel.split("/")
            group = parts[0] if len(parts) > 1 else "root"
            syms = store.conn.execute(
                """
                SELECT name, kind, start_line, signature
                FROM kg_symbols
                WHERE office_id = ? AND rel_path = ?
                ORDER BY start_line ASC
                LIMIT 10
                """,
                (office_id, rel),
            ).fetchall()
            nodes.append({
                "id": rel,
                "label": parts[-1],
                "group": group,
                "language": r["language"],
                "line_count": r["line_count"],
                "symbol_count": r["symbol_count"],
                "inbound_refs": r["inbound_refs"],
                "outbound_refs": r["outbound_refs"],
                "summary": r["summary"],
                "symbols": [dict(s) for s in syms],
            })

        edge_rows = store.conn.execute(
            """
            SELECT DISTINCT source_path, target_path, edge_kind
            FROM kg_edges
            WHERE office_id = ? AND edge_kind = 'imports' AND target_path != '' AND source_path != target_path
            """,
            (office_id,),
        ).fetchall()
        edges = [
            {"source": e["source_path"], "target": e["target_path"], "kind": e["edge_kind"]}
            for e in edge_rows
            if e["source_path"] in node_ids and e["target_path"] in node_ids
        ]

        return {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }


def build_context_packet(
    store: CritterStore, office_id: str, query: str, *, max_chars: int = 2400
) -> dict[str, Any]:
    """Build a surgical, token-budgeted context packet from SQLite KG to avoid full-file discovery waste."""
    hits = search_symbols(store, office_id, query, limit=10)
    lines: list[str] = ["[CritterHQ Knowledge Graph Context Packet — read only listed slices first]"]

    # Include compact workspace file map so agents never guess nonexistent paths (e.g. ui/app.py vs ui/monitor_view.js)
    with store.lock:
        all_files = [
            r["rel_path"]
            for r in store.conn.execute(
                "SELECT rel_path FROM kg_files WHERE office_id = ? ORDER BY rel_path ASC LIMIT 50",
                (office_id,),
            ).fetchall()
        ]
    if all_files:
        fmap = "Workspace files: " + ", ".join(all_files)
        if len(fmap) > min(460, max_chars // 4):
            fmap = fmap[: min(459, max_chars // 4)] + "…"
        lines.append(fmap)

    touched_files: list[str] = []
    seen_files: set[str] = set()

    for hit in hits:
        rel = hit["rel_path"]
        if rel not in seen_files:
            seen_files.add(rel)
            touched_files.append(rel)
        sig = hit["signature"] or hit["qualname"]
        doc = f" — {hit['docstring']}" if hit["docstring"] else ""
        entry = f"- {rel}:{hit['start_line']}-{hit['end_line']} [{hit['kind']}] {sig}{doc}"
        if sum(len(x) + 1 for x in lines) + len(entry) > max_chars - 400:
            break
        lines.append(entry)

    # Add 1-hop blast radius for top 2 matched files
    blast_notes: list[str] = []
    for rel in touched_files[:2]:
        dependents = get_blast_radius(store, office_id, rel, max_depth=2)
        if dependents:
            dep_str = ", ".join(f"{d['path']}(d{d['depth']})" for d in dependents[:6])
            blast_notes.append(f"- Impact if editing {rel}: {dep_str}")

    if blast_notes:
        lines.append("Blast radius:")
        for note in blast_notes:
            if sum(len(x) + 1 for x in lines) + len(note) <= max_chars:
                lines.append(note)

    text = "\n".join(lines)[:max_chars]
    return {
        "query": query,
        "matched_files": touched_files,
        "matched_count": len(hits),
        "char_count": len(text),
        "est_tokens": max(1, len(text) // 4),
        "packet": text,
    }


def build_tier0_search_dossier(
    store: CritterStore,
    office_id: str,
    workspace: Path,
    query: str,
    *,
    max_chars: int = 3200,
) -> dict[str, Any]:
    """Tier-0 zero-token SSD search: KG symbols + fast keyword grep across indexed files + compact line slices."""
    kg = build_context_packet(store, office_id, query, max_chars=min(1400, max_chars // 2))
    raw_terms = re.findall(r"[A-Za-z0-9_]{3,}", query.lower())
    terms: list[str] = []
    seen_t: set[str] = set()
    for t in raw_terms:
        if t in STOPWORDS or t in seen_t:
            continue
        seen_t.add(t)
        terms.append(t)
    terms = terms[:16]

    with store.lock:
        indexed_paths = [
            r["rel_path"]
            for r in store.conn.execute(
                "SELECT rel_path FROM kg_files WHERE office_id = ? ORDER BY rel_path ASC",
                (office_id,),
            ).fetchall()
        ]

    # Score indexed files by keyword hits + filename match bonus (skips test files unless query asks for test)
    wants_tests = any(t.startswith("test") for t in terms)
    scored: list[tuple[int, str, list[tuple[int, str]]]] = []
    for rel in indexed_paths:
        if not wants_tests and (rel.startswith("tests/") or rel.startswith("test_") or "/test_" in rel):
            continue
        fp = workspace / rel
        if not fp.is_file():
            continue
        try:
            file_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        file_hits: list[tuple[int, str]] = []
        matched_terms: set[str] = set()
        rel_low = rel.lower()
        name_hits = sum(1 for term in terms if term in rel_low)
        for idx, ln in enumerate(file_lines, start=1):
            low = ln.lower()
            for term in terms:
                if term in low:
                    matched_terms.add(term)
                    if len(file_hits) < 6:
                        file_hits.append((idx, ln.strip()[:120]))
                    break
        if matched_terms or name_hits:
            # Prefer files matching multiple distinct query terms + strong filename match bonus!
            is_doc = rel_low.endswith(".md")
            score = len(matched_terms) * 10 + name_hits * 22 + min(len(file_hits), 5) - (8 if is_doc else 0)
            scored.append((score, rel, file_hits or [(1, file_lines[0].strip()[:120] if file_lines else "")]))

    scored.sort(key=lambda x: (-x[0], x[1]))
    grep_files = [rel for _, rel, _ in scored[:5]]

    sections: list[str] = [kg["packet"]]
    if scored:
        grep_lines = ["=== TIER-0 SSD GREP MATCHES (0 tokens) ==="]
        for _, rel, fhits in scored[:5]:
            locs = ", ".join(f"L{ln}: {txt[:70]}" for ln, txt in fhits[:3])
            grep_lines.append(f"- {rel} -> {locs}")
        sections.append("\n".join(grep_lines))

        # Add compact verbatim slices around top 2 matched files so downstream agents know exact lines immediately
        slice_lines = ["=== TIER-0 VERBATIM SLICES ==="]
        budget_left = max(400, max_chars - sum(len(s) for s in sections) - 60)
        for _, rel, fhits in scored[:2]:
            fp = workspace / rel
            if not fp.is_file() or budget_left < 200:
                break
            try:
                all_ln = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            first_hit = fhits[0][0]
            lo = max(1, first_hit - 8)
            hi = min(len(all_ln), first_hit + 24)
            chunk = f"--- {rel}:{lo}-{hi} ---\n" + "\n".join(f"{i}: {all_ln[i - 1]}" for i in range(lo, hi + 1))
            if len(chunk) > budget_left:
                chunk = chunk[:budget_left]
            slice_lines.append(chunk)
            budget_left -= len(chunk) + 2
        if len(slice_lines) > 1:
            sections.append("\n".join(slice_lines))

    dossier = "\n\n".join(sections)[:max_chars]
    merged_files: list[str] = []
    for f in grep_files + kg["matched_files"]:
        if f not in merged_files:
            merged_files.append(f)

    return {
        "query": query,
        "matched_files": merged_files[:8],
        "grep_files": grep_files,
        "char_count": len(dossier),
        "est_tokens": max(1, len(dossier) // 4),
        "dossier": dossier,
    }
