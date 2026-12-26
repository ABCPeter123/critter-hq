## Summary
<!-- Concise summary of what changed and why. -->

## Inverse Trust Pyramid Verification Checklist
- [ ] **Architectural boundaries passed:** `python -B scripts/check_boundaries.py` (0 violations)
- [ ] **Full deterministic CI passed:** `python -B scripts/ci.py` (syntax, UI <100 KB budget, unit + live E2E)
- [ ] **New failure mode turned into a check:** If this PR fixes a bug or repeated mistake, a deterministic test or boundary rule was added so it cannot recur.
- [ ] **No secrets or runtime `.data/` DB files committed.**
