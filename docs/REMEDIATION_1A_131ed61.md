# Remediation of the Milestone 1A audit

- **Audit:** `AUDIT_1A_131ed61.md`, verdict NO-GO, 18 findings: 1 critical, 9 high, 7 medium, 1 low. The audited commit
  `131ed61` is published as `2a6e082` with identical files (`HISTORY_MAP.md`).
- **Status of every finding below is the implementer's claim.** "Corrected" means corrected and tested by its author. Only the
  independent re-review (`CODEX_REREVIEW_PROMPT_1A.md`) can close a finding. Milestone 1B stays frozen until then.

## Method
1. The auditor's script was run on a clean copy of `131ed61`, on Windows and WSL. All 18 findings reproduced with output
   identical to the recorded evidence.
2. The findings were traced to seven shared causes, and the corrections address those.
3. Each finding has regression tests with corrected expected values. Randomised tests cover the general invariants.
4. The auditor's original script and mutations, and further mutations, were run on the corrected code.

## Shared causes and the invariants that replace them

| Cause | Findings | Invariant now enforced |
|---|---|---|
| Facts known only from the whole history were dated back | F02, F03, F06 | State at t is a function of the records published by t |
| True state and known state shared one variable | F01, F04, F07 | A strategy sees a detached copy; unknown cash is not spendable; an unknowable share count stops the run |
| A flagged record could still be traded, a plausible one was excluded | F05, F16 | Impossible is never executable, whatever the policy; suspicious is reported, not excluded |
| Runs were not bound to their inputs and initial state | F08, F15, F18 | New strategy per scenario, run identities, calendar check, generator identity |
| Metrics used rounded returns instead of the value path | F09, F10 | Drawdowns come from values; no infinite results |
| Records were incomplete or too permissive | F11 to F14 | Whole-field parsing, truth and marks are kept, boundary events are recorded |
| Corporate actions without a bar were not replayed | F17 | All actions between two closes are replayed in order |

## Matrix

Tests are in `tests/unit/test_audit_131ed61.py` (named after the finding) unless stated. INV = `tests/unit/test_invariance.py`,
QUAL = `tests/unit/test_quality.py`.

| ID, severity, criterion | Root cause | Correction | Regression and adversarial evidence | Remaining limitation | Status |
|---|---|---|---|---|---|
| **F01** Critical, A1 | The context and its view referenced the full `MarketData` | Detached copies only. Range errors depend on visible bars and the calendar, not on hidden rows. Precomputed targets are labelled unverified | Walk over every object reachable from the context finds no dataset and no future value; a vandalising strategy changes nothing; INV replay | **Not a sandbox.** Hostile in-process Python is not contained. Agent-written strategies need a separate process, not built yet | Corrected for accidental access; isolation of untrusted code open by design |
| **F02** High, A1 A4 | Stale label used volume of the whole frozen run | Label evaluated on the prefix at each publication | Auditor's fixture: same order and fill in both futures; QUAL prefix test | None known | Corrected |
| **F03** High, A1 A4 | Late actions and bars relabelled earlier findings; split ratio used before publication | Checks are re-evaluated per publication epoch; event-based gaps with resolution times | Three auditor cases; QUAL randomised comparison of all active findings; INV | Membership has no publication dates | Corrected |
| **F04** High, A1 A3 | Actions applied by ex-date without `available_at` | Entitlement at the ex-date, cash at the first open after the announcement; late split affecting a holding refuses the run; decision basis uses announced splits | Cash path, holder who sold before the announcement, unannounced at the end, hidden basis, refusal | Value omits the dividend until announced; a run with a late split on a held symbol stops | Corrected |
| **F05** High, A4 A6 | A fill needed only a positive price | Admissible record: published by the next open, coherent OHLC, positive volume. Not overridable. Incoherent closes are not marks | 9 defects × 2 execution modes under an all-flag policy; INV checks every random fill | Zero volume or a missing bar cancels a fill after the event; fills above reported volume are disclosed, not capped | Corrected |
| **F06** High, A1 A5 | Inference looked at all later bars; settlement past the sample was dropped | Presumption at each session from published evidence, never undone; proceeds used from publication, with true-up; `claim` mode; `unsettled` table | Auditor's fixture in both futures; late proceeds in both modes; pending settlement; index exit; INV | A vendor gap right after an index exit is presumed a delisting and flagged. The frozen convention of booking an estimate as cash stays the default | Corrected |
| **F07** High, A2 | Lag compared only with the next fill | The decision must precede the next session open in both modes | Boundary at 17h29, 17h30 and 18h | Longer lags are unsupported | Corrected |
| **F08** High, A6 | One callable instance served all scenarios; reports compared only cash and dates | Factory per scenario with one seed; instances refused; first scenario repeated; run identity compared | Auditor's values 190/180/179/178; shared instance, shared class state, other data, configuration and seed refused; order independence in INV | Shared state that leaves the repeated scenario unchanged is not detected; factories are identified by name | Corrected |
| **F09** Medium | First equal peak kept; path cut after ruin | Last observation at the peak; full value path | Auditor's two series: 2 and 1; 4 | Convention, documented | Corrected |
| **F10** Medium | Overflowing intermediate results; drawdown from rounded returns | Scaled moments, log growth, NaN with reason, drawdown from values | Extreme paths against hand results | A period return beyond the float range raises | Corrected |
| **F11** Low | `$` accepts a trailing newline | Whole-field ASCII match | Newline, underscore, spaces, non-ASCII digits | None known | Corrected |
| **F12** Medium, A7 | Truth not stored; links followed | Truth stored and verified; regular files only; verified bytes are parsed | Cold and warm equality with and without events, tampering, redirected file (WSL) | Manifest does not prove origin | Corrected |
| **F13** Medium, A5 | Boundary events inferred from position | Requested events are recorded | Final-session delisting | None known | Corrected |
| **F14** Medium | Marks not recorded | `BacktestResult.marks` | Independent ledger replay from trades, events and marks in INV | The auditor's statement that trades and events alone are insufficient remains true | Corrected |
| **F15** Medium, A4 A5 | Only table contents were compared | Calendar compared | Other zone, other holidays | None known | Corrected |
| **F16** High, A4 | Heuristic pattern treated as an error to exclude | Only structural defects are excluded by default | Auditor's fixture: −20% in the default policy | Bad prints that look plausible stay tradable and flagged | Corrected |
| **F17** High, A3 A4 | Actions on sessions without a bar ignored in the dividend factor | Prior close translated through all splits; returns replay all actions | Factor 45 and flat return; QUAL; portfolio value | None known | Corrected |
| **F18** Medium, A7 | Cache key ignored the generator | Generator identity with numeric probe in the key | Key changes with the identity | Exact equality across stacks is not promised. **The tolerance contract needs the owner's ratification** | Corrected, contract pending |
| Surviving mutation | No test between spike and reversal | Eligibility asserted between the two, plus prefix test | Mutation now fails 7 tests | None known | Corrected |

## Validation

| Check | Windows (Python 3.13, pandas 3.1.1, numpy 2.5.4) | WSL (Python 3.14.4, pandas 2.3.3, numpy 2.3.5) |
|---|---|---|
| Full suite | 265 passed, 2 skipped | 267 passed |
| Auditor's original script | 17 of 18 defect cases no longer reproduce | same |
| Auditor's positive controls | 5 of 5 hold, one with an adapted call | same |
| Mutations (25, including the auditor's 5) | all caught except F12 links, which needs WSL | all caught |

- The two skips need permission to create symbolic links; WSL covers them.
- F14's defect case still "holds" because it states a fact about trades and events. The new marks table is the correction.
- The control `checks_metrics` passed a bare callable to `run_cost_scenarios`, which is now refused. With a factory instead,
  all its expected values hold.
- A further 120 random markets, not in the suite: no past result changed when the future was altered (120) or removed (119),
  and all 120 ledgers replayed. In one market a truncated run was refused, because the delisting notice preceded the
  publication of the symbol's last bars. The replay check stops with an error in that case; it does not pass silently.
- Evidence and scripts: `audit/131ed61/remediation/`. Each planted leak in INV proves that the replay check can fail.

## Disclosures
- **One existing test was changed.** `test_late_announced_split_is_suspicious_until_announced` asserted defect F03: a label using a
  later announcement, dated to the earlier close. It now asserts the point-in-time sequence. The reviewer should confirm this.
- **A defect in the first version of the F12 correction** was found by its regression test: entries without truth events were
  rejected as modified. Truth tables now have fixed types.
- **The "five pre-existing edits"** seen by the auditor had no content difference. They were line endings on Windows.
  `.gitattributes` now fixes them to LF.
- **Changed behaviour:** `stale_prices` and `spike_reversal` no longer exclude by default; a callable passed to
  `run_cost_scenarios` raises; late splits can stop a run; bare-instance results are refused in cost comparisons; cache
  format 2 regenerates old entries.
- Daily callbacks are about ten times slower than before, because visible data is copied at every decision.

## Decisions for the owner
1. Ratify the A7 contract: byte-identical within one pinned environment, 1e-12 relative across environments, one archived
   dataset for comparisons.
2. Keep the frozen convention of booking unverified delisting estimates as cash, or make `claim` the default.
3. Before agents may submit strategies: approve a separate-process runner (not part of Milestone 1A).
