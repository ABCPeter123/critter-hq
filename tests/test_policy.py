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

    def test_pure_questions_detected_as_readonly_even_in_edit_mode(self) -> None:
        from critter_hq.core.policy import is_read_only_question

        self.assertTrue(is_read_only_question("tell me the commands to run jarvis"))
        self.assertTrue(is_read_only_question("hey there how do i run the current jarvis system"))
        self.assertTrue(is_read_only_question("what does engine.py do?"))
        self.assertFalse(is_read_only_question("fix the bug in engine.py"))
        self.assertFalse(is_read_only_question("add luna and terra to codex models"))

    def test_stage_escalation_ladder_starts_lowest_functional_and_respects_disabled(self) -> None:
        from critter_hq.core.policy import build_stage_escalation_ladder

        # Search and Edit always start on free local GPU (qwen) first, then escalate to paid low -> medium
        s_ladder = build_stage_escalation_ladder("search", DEFAULT_OFFICE_SETTINGS)
        self.assertEqual(s_ladder[0]["provider"], "qwen")
        e_ladder = build_stage_escalation_ladder("edit", DEFAULT_OFFICE_SETTINGS)
        self.assertEqual([c["provider"] for c in e_ladder[:4]], ["qwen", "gemini", "codex", "gemini"])
        self.assertEqual(e_ladder[-1]["provider"], "claude")
        # Test stage is always Tier 0 deterministic (0 LLM tokens!)
        t_ladder = build_stage_escalation_ladder("test", DEFAULT_OFFICE_SETTINGS)
        self.assertEqual(t_ladder[0]["tier"], 0)
        self.assertEqual(t_ladder[0]["provider"], "orchestrator")
        # Independent review uses Bolt (Codex) to review Nova (Gemini), keeping Claude in reserve!
        r_ladder = build_stage_escalation_ladder("review", DEFAULT_OFFICE_SETTINGS, exclude_provider="gemini")
        self.assertEqual(r_ladder[0]["provider"], "codex")
        r_no_codex = build_stage_escalation_ladder("review", DEFAULT_OFFICE_SETTINGS, exclude_provider="codex")
        self.assertEqual(r_no_codex[0]["provider"], "gemini")
        # Disabled providers never appear in any ladder
        no_codex = merge_office_settings({"providers": {"codex": {"enabled": False}}})
        e_no_codex = build_stage_escalation_ladder("edit", no_codex)
        self.assertTrue(all(c["provider"] != "codex" for c in e_no_codex))

    def test_adaptive_effort_scales_by_complexity(self) -> None:
        from critter_hq.core.policy import classify_task_complexity, select_adaptive_effort

        self.assertEqual(classify_task_complexity("Fix typo in README"), "simple")
        self.assertEqual(classify_task_complexity("Fix the login validation check"), "moderate")
        self.assertEqual(classify_task_complexity("Investigate JARVIS latency bottleneck and refactor worker pipeline"), "complex")

        self.assertEqual(select_adaptive_effort("gemini", "edit", "simple", DEFAULT_OFFICE_SETTINGS), "low")
        self.assertEqual(select_adaptive_effort("gemini", "edit", "moderate", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("gemini", "edit", "complex", DEFAULT_OFFICE_SETTINGS), "high")
        # Review stays cheap (low on simple/moderate, medium on complex), and Claude stays low/medium
        self.assertEqual(select_adaptive_effort("codex", "review", "moderate", DEFAULT_OFFICE_SETTINGS), "low")
        self.assertEqual(select_adaptive_effort("codex", "review", "complex", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("claude", "review", "complex", DEFAULT_OFFICE_SETTINGS), "low")


if __name__ == "__main__":
    unittest.main()
