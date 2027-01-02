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
        self.assertTrue(is_read_only_question("why is jarvis slow?"))
        self.assertFalse(is_read_only_question("fix the bug in engine.py"))
        self.assertFalse(is_read_only_question("add luna and terra to codex models"))
        self.assertFalse(is_read_only_question("improve jarvis's speed and freefalls speed"))
        self.assertFalse(is_read_only_question("can you plan the solution to improve the speed and impement it"))
        self.assertFalse(is_read_only_question("you didnt finish my last prompt, finish it"))
        self.assertFalse(is_read_only_question("Allow mobile users to access the control"))
        self.assertFalse(is_read_only_question("Could you allow mobile access?"))
        self.assertTrue(is_read_only_question("Does this allow mobile access?"))
        self.assertTrue(is_read_only_question("What CLI flags does cli.py currently support and what file stores the tasks?"))
        self.assertTrue(is_read_only_question("What does the monitor display right now?"))
        self.assertTrue(is_read_only_question("Did it push the last commit?"))
        self.assertFalse(is_read_only_question("What caused the crash and please fix it"))
        self.assertFalse(is_read_only_question("again, i need this system to be smarter and actually determine these things on its own"))
        self.assertTrue(is_read_only_question("what do i need to run jarvis?"))
        self.assertTrue(is_read_only_question("give me the full comamnd to generate the R2 URL and how to update the secret"))
        self.assertTrue(is_read_only_question("Give me the command to update my API key"))
        self.assertFalse(is_read_only_question("Give me the command and please update the README"))
        self.assertFalse(is_read_only_question("for now, make the app deploy locally"))
        from critter_hq.core.policy import is_local_deploy_request
        self.assertTrue(is_local_deploy_request("for now, make the app deploy locally"))
        self.assertTrue(is_local_deploy_request("start the app"))
        self.assertFalse(is_local_deploy_request("fix the crash and deploy locally"))
        self.assertFalse(is_local_deploy_request("how do i deploy the app locally?"))
        from critter_hq.core.policy import is_bug_diagnosis_question
        self.assertTrue(is_bug_diagnosis_question("The UI is mismatched in the floor plan, please check"))
        self.assertTrue(is_bug_diagnosis_question("why is jarvis slow?"))
        self.assertFalse(is_bug_diagnosis_question("tell me the commands to run jarvis"))
        self.assertFalse(is_bug_diagnosis_question("What CLI flags does cli.py currently support?"))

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

        # Default simple/moderate runs use medium effort (+~50% reasoning depth); complex promotes to high; Claude stays reserve.
        self.assertEqual(select_adaptive_effort("gemini", "edit", "simple", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("gemini", "edit", "moderate", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("gemini", "edit", "complex", DEFAULT_OFFICE_SETTINGS), "high")
        self.assertEqual(select_adaptive_effort("codex", "edit", "simple", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("codex", "review", "simple", DEFAULT_OFFICE_SETTINGS), "low")
        self.assertEqual(select_adaptive_effort("codex", "review", "moderate", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("codex", "review", "complex", DEFAULT_OFFICE_SETTINGS), "medium")
        self.assertEqual(select_adaptive_effort("claude", "review", "complex", DEFAULT_OFFICE_SETTINGS), "low")

        from critter_hq.core.policy import select_adaptive_model
        self.assertEqual(select_adaptive_model("gemini", "edit", "simple", DEFAULT_OFFICE_SETTINGS), "gemini-4-hydrogen")
        self.assertEqual(select_adaptive_model("gemini", "edit", "moderate", DEFAULT_OFFICE_SETTINGS), "gemini-helium")
        self.assertEqual(select_adaptive_model("gemini", "edit", "complex", DEFAULT_OFFICE_SETTINGS), "gemini-helium")
        self.assertEqual(select_adaptive_model("gemini", "edit", "complex", DEFAULT_OFFICE_SETTINGS, escalated=True), "gemini-4-neon")
        self.assertEqual(select_adaptive_model("codex", "review", "simple", DEFAULT_OFFICE_SETTINGS), "gpt-6-luna")
        self.assertEqual(select_adaptive_model("codex", "edit", "simple", DEFAULT_OFFICE_SETTINGS), "gpt-6.1-terra")
        self.assertEqual(select_adaptive_model("codex", "edit", "moderate", DEFAULT_OFFICE_SETTINGS), "gpt-6.2-sol")
        self.assertEqual(select_adaptive_model("codex", "edit", "complex", DEFAULT_OFFICE_SETTINGS), "gpt-6.2-sol")
        self.assertEqual(select_adaptive_model("codex", "review", "complex", DEFAULT_OFFICE_SETTINGS), "gpt-6.1-terra")
        self.assertEqual(select_adaptive_model("codex", "edit", "complex", DEFAULT_OFFICE_SETTINGS, escalated=True), "gpt-6.2-sol")

    def test_automatic_review_uses_low_model_when_high_cost_is_disabled(self) -> None:
        from critter_hq.core.policy import build_stage_escalation_ladder, DEFAULT_OFFICE_SETTINGS
        ladder = build_stage_escalation_ladder("review", DEFAULT_OFFICE_SETTINGS, exclude_provider="qwen", allow_high_cost=False)
        codex = next(item for item in ladder if item["provider"] == "codex")
        self.assertEqual((codex["model"], codex["effort"]), ("gpt-6-luna", "low"))

    def test_quota_guards_cover_all_8_exhaustion_combinations(self) -> None:
        from itertools import product
        from critter_hq.core.policy import (
            apply_quota_guards,
            evaluate_provider_quotas,
            is_quota_exhausted_error,
            plan_quota_reroute,
        )

        # Runtime error detection
        self.assertTrue(is_quota_exhausted_error("HTTP 429 Too Many Requests"))
        self.assertTrue(is_quota_exhausted_error("You hit your usage limit. Resets in 2h."))
        self.assertFalse(is_quota_exhausted_error("SyntaxError: unexpected EOF"))

        def _make_q(pct_map: dict[str, float]) -> dict[str, dict]:
            return {
                p: {
                    "available": True,
                    "five_hour": {"remaining_percent": pct},
                    "weekly": {"remaining_percent": 80.0},
                }
                for p, pct in pct_map.items()
            }

        # Verify ALL 2^3 = 8 combinations of paid provider exhaustion!
        seen_modes: set[str] = set()
        for g_out, c_out, k_out in product((False, True), repeat=3):
            pcts = {
                "gemini": 2.0 if g_out else 80.0,
                "codex": 0.0 if c_out else 80.0,
                "claude": 4.5 if k_out else 80.0,
            }
            qs = evaluate_provider_quotas(_make_q(pcts))
            expected_ex = {p for p, out in (("gemini", g_out), ("codex", c_out), ("claude", k_out)) if out}
            self.assertEqual(qs["exhausted"], expected_ex)
            seen_modes.add(qs["mode"])

            # apply_quota_guards must NEVER leave all providers disabled (qwen anchor always survives!)
            eff = apply_quota_guards(DEFAULT_OFFICE_SETTINGS, qs)
            for p in expected_ex:
                self.assertFalse(eff["providers"][p]["enabled"])
            self.assertTrue(any(eff["providers"][p]["enabled"] for p in ("qwen", "gemini", "codex", "claude")))
            # Every routing entry must point at an ENABLED provider
            for r in eff["routing"].values():
                self.assertTrue(eff["providers"][r["provider"]]["enabled"])

            plan = plan_quota_reroute(expected_ex)
            self.assertEqual(plan["mode"], qs["mode"])
            self.assertTrue(len(plan["edit_order"]) >= 1)

        self.assertEqual(len(seen_modes), 8)

        # Quota-Saver mode: <=20% steps effort down (medium -> low)
        low_qs = evaluate_provider_quotas(_make_q({"gemini": 15.0, "codex": 80.0, "claude": 80.0}))
        self.assertIn("gemini", low_qs["low"])
        low_eff = apply_quota_guards(DEFAULT_OFFICE_SETTINGS, low_qs)
        self.assertEqual(low_eff["providers"]["gemini"]["effort"], "low")

        # Live quota balancing distributes primary edits evenly (>2% gap picks higher remaining; ties alternate 50/50!)
        from critter_hq.core.policy import choose_balanced_editor_order
        q_bal_codex = evaluate_provider_quotas(_make_q({"gemini": 74.0, "codex": 80.0, "claude": 50.0}))
        self.assertEqual(choose_balanced_editor_order(DEFAULT_OFFICE_SETTINGS, q_bal_codex)[:2], ["codex", "gemini"])
        q_bal_gem = evaluate_provider_quotas(_make_q({"gemini": 80.0, "codex": 74.0, "claude": 50.0}))
        self.assertEqual(choose_balanced_editor_order(DEFAULT_OFFICE_SETTINGS, q_bal_gem)[:2], ["gemini", "codex"])
        q_tied = evaluate_provider_quotas(_make_q({"gemini": 80.0, "codex": 80.0, "claude": 50.0}))
        self.assertEqual(choose_balanced_editor_order(DEFAULT_OFFICE_SETTINGS, q_tied, last_editor="gemini")[:2], ["codex", "gemini"])
        self.assertEqual(choose_balanced_editor_order(DEFAULT_OFFICE_SETTINGS, q_tied, last_editor="codex")[:2], ["gemini", "codex"])

    def test_dynamic_run_quota_cap_scales_with_reset_time(self) -> None:
        import datetime as dt
        from critter_hq.core.policy import compute_dynamic_run_quota_cap

        now_ts = dt.datetime(2026, 12, 30, 12, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        in_4h5 = dt.datetime(2026, 12, 30, 16, 30, 0, tzinfo=dt.timezone.utc).isoformat()
        in_30m = dt.datetime(2026, 12, 30, 12, 30, 0, tzinfo=dt.timezone.utc).isoformat()

        # Early in window (4.5h left, 100% rem): comfortable ~15% cap so rich runs & multi-wave tasks finish
        cap_early = compute_dynamic_run_quota_cap(100.0, in_4h5, now_epoch=now_ts)
        self.assertGreaterEqual(cap_early, 10.0)
        self.assertLessEqual(cap_early, 20.0)

        # Near reset (30m left, 60% rem): generous cap ("use it or lose it")
        cap_late = compute_dynamic_run_quota_cap(60.0, in_30m, now_epoch=now_ts)
        self.assertEqual(cap_late, 35.0)

        # Low quota far from reset (4.5h left, 18% rem): tightened to ~5%
        cap_low = compute_dynamic_run_quota_cap(18.0, in_4h5, now_epoch=now_ts)
        self.assertEqual(cap_low, 5.0)

        # Exhausted (<=5% rem): 0.0
        self.assertEqual(compute_dynamic_run_quota_cap(5.0, in_30m, now_epoch=now_ts), 0.0)


if __name__ == "__main__":
    unittest.main()
