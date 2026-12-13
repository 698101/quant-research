# Milestone 1A progress checkpoint

Branch: `dev/milestone-1a`. Manually supervised. No orchestrator runs, no paid calls, synthetic data only.
Do not merge into `main` without owner approval.

**How to test:**
- Windows: `py -m pytest -q`
- Sandbox stack (pandas 2.3), from WSL Ubuntu: `python3 -s -m pytest -q`, with pytest made available
  through `PYTHONPATH`.

| # | Task | Status | Commit | Tests |
|---|------|--------|--------|-------|
| 1 | `qr/data/model.py` and `qr/data/calendar.py`: schema, `available_at`, as-of access, corporate actions, adjusted versus raw (A1, A3) | done | 39741da | `tests/unit/test_model.py` |
| 2 | `qr/data/sources.py`: PriceSource, CsvSource, SyntheticSource with defect scenarios, Parquet/CSV cache, provenance and fingerprints (A7); membership schema in model | done | 20295b8 | `tests/unit/test_sources.py` |
| 3 | `qr/data/quality.py`: findings with severity and point-in-time `known_at`, stop/exclude/flag policies, exclusion audit, point-in-time eligibility, universe membership (A4, A5) | done | 63c6cae, c606680 | `tests/unit/test_quality.py` |
| 4 | `qr/backtest/engine.py`: strategy-agnostic targets or point-in-time callable, decision/execution separation, raw-price fills, splits and dividends, costs with 1×/2×/3× scenarios, volume cap, delisting policies, quality integration, daily accounting identities (A2, A3, A5, A6) | done | 8b38bf5 (amended in task 5) | `tests/unit/test_backtest.py` |
| 5 | `qr/metrics.py`: return and risk metrics, drawdown episodes, turnover, exposure, hit rate; net, simulated zero-cost and cost-attribution views (A6) | done | see git log | `tests/unit/test_metrics.py` |

**Rules:**
- Implementation tests live in `tests/unit/`.
- Future independent acceptance tests go in `tests/acceptance/`, written separately.
- The orchestrator's hidden tests are not consulted.

Design notes: `docs/DESIGN_1A.md`.

**Status:** all five tasks are implemented at `131ed61`, where 144 tests pass on Windows (pandas 3.1.1, numpy 2.5.4)
and on the WSL stack (pandas 2.3.3, numpy 2.3.5). The independent audit of that commit returned **NO-GO / NOT APPROVED**:
1 critical, 9 high, 7 medium and 1 low finding (`AUDIT_1A_131ed61.md`). Milestone 1A is therefore **not validated** and
Milestone 1B stays frozen.

## Work in progress

| Work | Files | Who | State |
|---|---|---|---|
| Remediation of audit findings F01 to F18 | all of `qr/`, `tests/unit/` | owner, with Claude Code | in progress and unpublished; corrections drafted, regression tests and the cross-platform run incomplete. No finding is closed |
| Independent re-audit of the corrected commit | none | Codex, launched by the owner | waiting for the remediation |

Until the remediation is published, the published code has all 18 defects.

## Useful work that does not collide with it

- Recompute the formulas in `DESIGN_1A.md` by hand and report discrepancies as issues.
- Study the audit report and propose further counterexamples as small synthetic fixtures.
- Set up the project on a clean macOS or Linux machine and report problems.
- Review the Milestone 1B section of `QUANT_MILESTONE_1.md`. Comments only: implementation is frozen.
