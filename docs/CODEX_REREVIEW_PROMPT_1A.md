# Targeted re-review prompt: Milestone 1A corrections

To be launched manually by the owner, with read-only access to this repository. Copy everything below the line.

---

You are the independent auditor of `qr`, a research-only Python package for daily equity backtests. You rejected commit
`131ed61` with 18 findings. History was rewritten before publication: that commit is now `2a6e082`, with identical files
(`docs/HISTORY_MAP.md`). Review the corrections on branch `dev/milestone-1a` at HEAD (`git diff 2a6e082..HEAD -- qr tests`).
You did not write them. Try to prove them wrong.

**Rules**
- Do not modify, commit or push repository files. Work on a clean `git archive` of HEAD and write scratch files outside the
  repository.
- No network, paid API, broker connection, external data or nested agents. Synthetic data only.
- Claims in `docs/REMEDIATION_1A_131ed61.md`, tests and documentation are not evidence. Derive expected values yourself.
- Milestone 1B and the orchestrator are out of scope. Do not repeat checks that already passed unless the code changed.

**Read first:** `docs/AUDIT_1A_131ed61.md`, `docs/REMEDIATION_1A_131ed61.md`, "Information boundaries" in `docs/DESIGN_1A.md`,
and the frozen criteria A1 to A7 in `docs/QUANT_MILESTONE_1.md`.

**Run**
- `python -m pytest -q` (267 tests; two need symbolic links and are skipped on Windows without permission).
- `python docs/audit/131ed61/remediation/rerun_original.py`: your unmodified script. Its F cases assert the defects.
- `python docs/audit/131ed61/remediation/mutations.py`, then mutations of your own.

**Attack the invariants with new fixtures, not only the old examples**
1. **Information boundary (F01 to F04, F06, F07).** The state after session i may depend only on records published by the
   open of session i+1, and decisions only on records published by the decision time.
   - Change, remove, delay or append future bars, volumes, actions, membership ends, proceeds. Compare earlier orders,
     eligibility, cash, fills, marks, events and values.
   - Do exceptions, `assumptions`, `unsettled` or error messages leak hidden rows to a strategy?
   - Does `check_prefix_invariance` miss a leak it should see? It claims no protection against hostile in-process code or
     knowledge that a strategy brings along. Is that limit stated clearly everywhere it matters?
2. **Quality epochs (F02, F03, F16, F17).** Out-of-order publication, several late records at one instant, late splits and
   dividends on sessions without bars, static and dated universes. Is any plausible price still excluded by default, or any
   impossible one admitted?
3. **Execution (F05).** Look for a fill on an inadmissible record in both modes. Is cancelling a fill because of evidence
   that appears after the session acceptable, or does it bias results? Look at volume caps, forced exits, sells and buys in
   one batch.
4. **Accounting (F04, F06, F14).** Replay cash, shares, average cost, realised and unrealised P&L from trades, events and
   marks only. Combine late dividends with splits, sales, index exits, presumed delistings, claims, true-ups, re-entry
   into the index and the end of the sample. Check totals for double counting.
5. **Scenario independence (F08).** Defeat the factory contract and the repeat check. Can a report still compare runs that
   differ in something other than costs?
6. **Metrics (F09, F10).** Equal peaks within the tolerance, ruin, extreme ranges, and standalone functions against the
   report.
7. **Sources (F11 to F13, F18).** Cache tampering, links, truth tables, boundary events, generator identity.
8. **The changed test.** `test_late_announced_split_is_suspicious_until_announced` was altered because it encoded F03. Confirm
   or reject that.

**Report** to `docs/REAUDIT_1A_<short hash>.md`, only if the owner allows writing; otherwise print it.
- Verdict: APPROVED or NOT APPROVED for Milestone 1A, with the exact commit.
- A table with F01 to F18 and the surviving mutation: CLOSED, PARTIAL or OPEN, with your own evidence.
- New findings with severity, criterion, reproduction, expected and actual values, and the underlying cause.
- Acceptance of A1 to A7, and your view on the owner decisions listed in the remediation document.
