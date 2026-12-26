"""Tests for core cost guardrails, secret redaction, and visual station mapping."""
from __future__ import annotations

import unittest

from critter_hq.core.policy import normalize_agent, redact_secrets, station_for_state, validate_cost_policy


class TestPolicy(unittest.TestCase):
    def test_agent_aliases(self) -> None:
        self.assertEqual(normalize_agent("Mochi"), "qwen")
        self.assertEqual(normalize_agent("qwen-code"), "qwen")
        self.assertEqual(normalize_agent("Bolt"), "codex")
        self.assertEqual(normalize_agent("Nova"), "gemini")
        self.assertEqual(normalize_agent("Pip"), "orchestrator")
        with self.assertRaises(ValueError):
            normalize_agent("nonexistent")

    def test_cost_policy_blocks_high_effort_by_default(self) -> None:
        validate_cost_policy("codex", "low")
        validate_cost_policy("gemini", "low")
        with self.assertRaises(ValueError):
            validate_cost_policy("codex", "high")
        with self.assertRaises(ValueError):
            validate_cost_policy("gemini", "xhigh")
        validate_cost_policy("codex", "high", allow_high_cost=True)

    def test_secret_redaction(self) -> None:
        self.assertEqual(redact_secrets("token=supersecret123 ok", ["supersecret123"]), "token=[REDACTED] ok")

    def test_station_mapping(self) -> None:
        self.assertEqual(station_for_state("qwen", "sleeping"), "nap_zone")
        self.assertEqual(station_for_state("orchestrator", "sleeping"), "boss_desk")
        self.assertEqual(station_for_state("qwen", "reading_kg"), "cabinet")
        self.assertEqual(station_for_state("codex", "coding"), "desk_codex")
        self.assertEqual(station_for_state("gemini", "chatting"), "lounge")
        self.assertEqual(station_for_state("orchestrator", "celebrating"), "whiteboard")


if __name__ == "__main__":
    unittest.main()
