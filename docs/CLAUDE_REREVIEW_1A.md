# Independent review request · Milestone 1A round two

Independently validate the owner-supplied exact commit of `dev/milestone-1a`. Record its SHA. Work on a
clean archive and diff against `2a99480`. Use local synthetic inputs only, zero additional spend, no
orchestrator, broker, network, nested agents, branch changes or 1B work. Leave the implementation and
independent evidence intact. The author cannot approve the remediation.

Read the frozen A1–A7 table, [last review](REAUDIT_1A_2a99480.md), preserved evidence under
`docs/audit/2a99480/`, [design](DESIGN_1A.md) and [matrix](REMEDIATION_1A_2a99480.md).
Treat all implementer results as claims. Recompute corrected outcomes independently. Run the full suite,
selected mutations and new adversarial probes. The old scripts assert the defects and may stop early.

1. Test the decision and next-open cutoffs separately, including one-nanosecond boundaries, lag, changing
   hidden prices, volume, missing legs, mixed sell/buy batches, reservations, claims, diagnostics and final rows.
   Plant an intraday information leak and check that replay detects it.
2. Reconcile each live and detached lot from trades, events and marks. Challenge two estates with reversed
   or simultaneous notices, a late split or dividend, re-entry and near-terminal payment. Verify the founder's
   claim default and explicit cash mode. Challenge stale mark adoption and zero-mark recovery statistics.
3. Test physical quantity bounds, participation, ambiguous execution quarantine, equivalent factory state,
   parameter collisions, experiment mixing and zero drag. Recompute scaled downside and audit quality epochs.
4. Confirm the changed legacy tests preserve legitimate assertions. Review the original eleven closures for
   regressions. Use a single canonical archive for comparisons. Cross-stack tolerance is 1e-12 relative with
   appropriate absolute tolerance near zero. Hostile-code isolation remains a prerequisite for autonomous use.

Report GO / CONDITIONAL GO / NO-GO for the exact SHA, A1–A7 verdicts, all R01–R08 dispositions, severity,
financial impact, reproducible counterexamples, required changes and bounded limitations. Keep 1B frozen
pending independent approval and the owner's decision.
