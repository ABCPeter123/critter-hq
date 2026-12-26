"""Tests for core cost guardrails, secret redaction, and visual station mapping."""
from __future__ import annotations

import unittest

from critter_hq.core.policy import (
    DEFAULT_OFFICE_SETTINGS,
    classify_task_type,
    merge_office_settings,
    normalize_agent,
    redact_secrets,
    resolve_route,
    station_for_state,
    validate_cost_policy,
)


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

    def test_deterministic_routing_blocks_disabled_codex_and_falls_back(self) -> None:
        cfg = merge_office_settings({"providers": {"codex": {"enabled": False}}})
        # Explicit request for disabled Codex must raise deterministically
        with self.assertRaises(ValueError):
            resolve_route(cfg, task_type="architecture", explicit_provider="codex")
        # Auto architecture task must fall back to an enabled provider (never Codex!)
        route = resolve_route(cfg, task_type="architecture")
        self.assertNotEqual(route["provider"], "codex")
        self.assertTrue(cfg["providers"][route["provider"]]["enabled"])

    def test_custom_model_and_effort_per_task_type(self) -> None:
        cfg = merge_office_settings({
            "routing": {"review": {"provider": "gemini", "model": "gemini-helium", "effort": "medium"}},
        })
        route = resolve_route(cfg, task_type="review")
        self.assertEqual(route["provider"], "gemini")
        self.assertEqual(route["model"], "gemini-helium")
        self.assertEqual(route["effort"], "medium")
        self.assertEqual(classify_task_type("Please review my PR"), "review")
        self.assertEqual(classify_task_type("Refactor the architecture"), "architecture")
        self.assertEqual(classify_task_type("Fix the login bug"), "coding")
        self.assertEqual(classify_task_type("i want luna and terra for codex and move subagent option"), "coding")
        self.assertEqual(classify_task_type("Explain how KG works"), "analysis")


if __name__ == "__main__":
    unittest.main()
