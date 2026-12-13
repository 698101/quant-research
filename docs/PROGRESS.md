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
| 4 | `qr/backtest/engine.py`: strategy-agnostic targets or point-in-time callable, decision/execution separation, raw-price fills, splits and dividends, costs with 1×/2×/3× scenarios, volume cap, delisting policies, quality integration, daily accounting identities (A2, A3, A5, A6) | done | 8b38bf5 (amended in task 5) | `tests/unit/test_backtest.py`, `test_invariance.py` |
| 5 | `qr/metrics.py`: return and risk metrics, drawdown episodes, turnover, exposure, hit rate; net, simulated zero-cost and cost-attribution views (A6) | done | see git log | `tests/unit/test_metrics.py` |

**Rules:**
- Implementation tests live in `tests/unit/`.
- Future independent acceptance tests go in `tests/acceptance/`, written separately.
- The orchestrator's hidden tests are not consulted.

Design notes: `docs/DESIGN_1A.md`. Audit regressions: `tests/unit/test_audit_131ed61.py`.

## Round three checkpoint (current)

Milestone 1A remains **NOT APPROVED**. Claude's independent review of `16e67ff` returned NO-GO with one blocker
([report](REAUDIT_1A_16e67ff.md), preserved in `6334cf0`). The owner then assigned the correction to Claude.

| Work | State |
|---|---|
| N1, verified recovery matched by listing episode | Corrected, awaiting independent review |
| N2, late closes of outstanding claims | Corrected, awaiting independent review |
| N3 and N4 | Deferred by the owner. See the [limitations register](REMEDIATION_1A_16e67ff.md#limitations-register) |
| Tests | WSL 441 passed. Windows 439 passed, 2 link skips. Mutations 56 of 56 ([output](round3_mutations.txt)) |
| Next | Targeted review by Codex, launched by the owner: [prompt](CODEX_REVIEW_PROMPT_1A_R3.md) |

Please do not change `qr/` or `tests/unit/` until that review is done. A8 belongs to Milestone 1B, which stays frozen.

## Round two checkpoint (superseded)

Independent re-review of `2a99480` returned NO-GO. The owner assigned
Codex implementation responsibility after that review. The report, scripts and evidence are preserved in `2ddb605`.
Claude then reviewed the result, `16e67ff`. Milestone 1B remains frozen.

| Work | Checkpoint |
|---|---|
| Decision and ledger clocks | Pending batches, reservations, confirmation timestamps, snapshots and two-cut replay implemented. |
| Recovery and marks | Episode rights, claim default, legacy true-ups, visible terminal items and delayed marks implemented. |
| Execution, identity, metrics, evidence | Liquidity bound, comparison exclusions, deterministic replays, downside scaling and evidence epochs implemented. |
| Platform checks | WSL 286 passed. Windows 284 passed, 2 link skips. Paired 4,304-bar fixture and 125-session NAV passed. |
| Mutation checks | 40/40 detected on WSL. See [evidence](round2_mutations.txt). |
| Review | Completed by Claude: NO-GO. [Review brief](CLAUDE_REREVIEW_1A.md) and [matrix](REMEDIATION_1A_2a99480.md). |

## Founder decisions

Use one canonical archive for strategy comparisons. Allow 1e-12 relative numeric differences across environments
with explicit absolute tolerances near zero. Unverified recoveries default to non-spendable claims.
The conservative reservation of cash for pending buys is accepted as a modelling limitation.
Isolate arbitrary generated strategy code before autonomous execution.

## Useful work that does not collide with it

- Recompute the formulas in `DESIGN_1A.md` by hand and report discrepancies as issues.
- Propose further counterexamples as small synthetic fixtures.
- Set up the project on a clean macOS or Linux machine and report problems.
- Review the Milestone 1B section of `QUANT_MILESTONE_1.md`. Comments only: implementation is frozen.
- Prototypes of research agents belong in your own fork. They are not integrated without the owner's approval.
