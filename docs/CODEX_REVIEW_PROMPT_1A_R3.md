# Targeted review prompt: Milestone 1A, round three

To be launched by the owner. Copy everything below the line and add the exact commit.

---

You are the independent reviewer of two corrections in `quant-research`, branch `dev/milestone-1a`, at the commit the owner names.
Claude reviewed `16e67ff` (NO-GO, blocker N1) and then implemented the corrections, so Claude cannot approve them. You wrote the
recovery code that N1 corrects. Disclose that in your report.

**Scope.** Only N1 (recovery attribution), N2 (late closes of claims) and regressions caused by them.
`git diff 16e67ff..<commit> -- qr tests`: one implementation file and one new test file. Do not repeat the full audit.

**Rules.** Work on a clean `git archive`. Do not change code, tests or existing evidence. No commit, push, network, paid API,
broker, orchestrator, nested agents or Milestone 1B work. Synthetic data only. Treat the author's results as claims.

**Read:** `docs/REAUDIT_1A_16e67ff.md` (findings), `docs/REMEDIATION_1A_16e67ff.md` (corrections, limitations register).

**Check, with your own hand-calculated cases**
1. **Attribution.** Membership end, last trade, presumption, announcement and settlement in any order. Two or more estates,
   overlapping claims, notices in reverse order or at the same open, re-entry with a live lot, both modes. Try to make a verified
   row pay the wrong lot, pay twice, or disappear without an error.
2. **Episodes.** Is the membership start a sound identity within the frozen scope? Are L2 and L3 in the register acceptable, or do
   they block?
3. **Late closes.** Cutoff equality and one nanosecond later. No change to earlier snapshots or ledgers, no cash, no effect after
   payment, no closes from another episode. Splits between the close and the presumption.
4. **Cash mode.** Is it right not to revise a booked estimate, given that the run discloses it?
5. **Accounting.** Rebuild cash, claims, realised and unrealised P&L from trades, events and marks. Pair claims with payments by
   `(symbol, episode)`.
6. **Refusals.** Are the new refusals (ambiguous lot, two rows for one episode) justified, and independent of hidden records?

**Run once:** `python -B -m pytest -q` (441 on Linux; 439 and 2 skips on Windows without link permission),
`python -B docs/mutations_round3.py 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 47 53`, and
`PYTHONPATH=. python -B docs/fuzz_round3.py 0 20`. In `docs/audit/16e67ff/review_cases.py` the N1 and N2 assertions state the old
defects and must fail.

**Report** to `docs/REAUDIT_1A_<short hash>.md`, uncommitted: GO, CONDITIONAL GO or NO-GO for the exact commit; N1, N2, R03, F06 and
A5 as CLOSED, PARTIAL or OPEN; new findings with severity and a reproducible case; whether Milestone 1B may start. N3, N4 and the
reservation policy were deferred or accepted by the owner. Report only a reason why they must block.
