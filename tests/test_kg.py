"""Tests for SSD-first AST -> SQLite Knowledge Graph, incremental hashing, and recursive blast radius."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from critter_hq.kg.indexer import index_office_workspace
from critter_hq.kg.query import build_context_packet, get_blast_radius, search_symbols, trace_callers
from critter_hq.store.db import CritterStore


class TestKnowledgeGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "sample_project"
        self.ws.mkdir()
        (self.ws / "core_math.py").write_text(
            '"""Math utilities."""\n\ndef compute_tax(amount: float) -> float:\n    """Compute regional sales tax."""\n    return amount * 0.13\n',
            encoding="utf-8",
        )
        (self.ws / "checkout.py").write_text(
            'import core_math\n\ndef finalize_order(total: float) -> float:\n    return total + core_math.compute_tax(total)\n',
            encoding="utf-8",
        )
        (self.ws / "api.py").write_text(
            'import checkout\n\ndef handle_checkout(total: float) -> float:\n    return checkout.finalize_order(total)\n',
            encoding="utf-8",
        )
        self.store = CritterStore(self.root / "kg.db")
        self.office = self.store.register_office("Sample", self.ws)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_incremental_indexing_skips_unchanged(self) -> None:
        oid = self.office["office_id"]
        first = index_office_workspace(self.store, oid, self.ws)
        self.assertEqual(first["indexed"], 3)
        self.assertEqual(first["skipped_unchanged"], 0)

        second = index_office_workspace(self.store, oid, self.ws)
        self.assertEqual(second["indexed"], 0)
        self.assertEqual(second["skipped_unchanged"], 3)

    def test_fts_search_callers_and_multihop_blast_radius(self) -> None:
        oid = self.office["office_id"]
        index_office_workspace(self.store, oid, self.ws)

        hits = search_symbols(self.store, oid, "compute_tax sales tax")
        self.assertTrue(any(h["symbol_name"] == "compute_tax" for h in hits))

        callers = trace_callers(self.store, oid, "compute_tax")
        self.assertTrue(any(c["source_path"] == "checkout.py" for c in callers))

        blast = get_blast_radius(self.store, oid, "core_math.py", max_depth=2)
        paths = {b["path"]: b["depth"] for b in blast}
        self.assertEqual(paths.get("checkout.py"), 1)
        self.assertEqual(paths.get("api.py"), 2)

    def test_context_packet_respects_budget(self) -> None:
        oid = self.office["office_id"]
        index_office_workspace(self.store, oid, self.ws)
        pkt = build_context_packet(self.store, oid, "compute_tax", max_chars=800)
        self.assertLessEqual(pkt["char_count"], 800)
        self.assertIn("core_math.py", pkt["packet"])
        self.assertIn("Blast radius", pkt["packet"])

    def test_stopwords_filter_short_filler_words(self) -> None:
        from critter_hq.kg.query import _fts_query_terms
        expr = _fts_query_terms("i want to display the monitor for paid agents")
        self.assertNotIn('"to"*', expr)
        self.assertNotIn('"want"*', expr)
        self.assertIn('"monitor"*', expr)
        self.assertIn('"paid"*', expr)


if __name__ == "__main__":
    unittest.main()
