# Milestone 1A · Third remediation round

**NOT APPROVED.** Claude implemented this round after its own [review of `16e67ff`](REAUDIT_1A_16e67ff.md) (NO-GO, one blocker).
Results below are the implementer's. Codex decides through the [targeted review](CODEX_REVIEW_PROMPT_1A_R3.md). Milestone 1B
stays frozen. The review report, its scripts and its evidence were committed unchanged in `6334cf0` before any correction.

## N1 · High · Verified recovery ignored when its date differed from the membership end
**Cause.** A presumed delisting stored the entitlement under `(symbol, membership end)`. A verified row looked for it under
`(symbol, last trading date)`. If the dates differed, nothing matched and the row was dropped without a message.

**Correction.** Entitlements are identified by **listing episode**: the sessions from one membership start up to the next. A
verified row belongs to the episode that contains its last trading date. Each date now has one role:

| Date | Role | Where |
|---|---|---|
| Membership end | Makes the holding ineligible; starts the check for a presumption | `membership.end_date` |
| Last trading date | Selects the episode of a verified row. Never compared with another date | `delistings.last_date` |
| Presumption | First session after the membership end without a published bar | claim event, `time` |
| Announcement | From then on the row may be used | `delistings.available_at` |
| Settlement | First open after the last trading date and the announcement | payment event, `time` |
| Entitlement identity | Symbol and first session of the episode | `episode` in events, marks and unsettled items |

There is no separate input for a legal delisting effective date. It has no cash effect here: payment follows the announcement.

**No silent loss.** A verified row for a lot that was held must reach that lot or its claim. Otherwise the run stops. So do two
verified rows for one episode. A row for a security that was never held has no effect.

**Related case.** If trading resumes after a false presumption and the stock splits, the payment is converted into the share
basis of the claim. The run stops if that split is published too late to have been used, as for live positions.

## N2 · Medium · A claim ignored a later-published last close
**Cause.** Late closes were adopted for live positions only.

**Correction.** In claim mode, the estimate follows the newest coherent close of the claim's own episode, from the first ledger
cutoff after that close is published. `recovery_fraction` and known splits apply. Cash never changes, earlier sessions and
decisions never change, and after payment the claim no longer exists. A presumption also uses every close published by its
deadline.

**Cash mode** does not revise an estimate that was already booked, because a higher close would create spendable cash. The run
carries an assumption that says so. Verified proceeds still correct the amount.

## Results

Final value for 10 shares bought with $100 and verified proceeds of $4 per share. Correct: $40.

| Membership ends on session | Last trade 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | 40 (was 40) | 40 (was 100) | 40 (was 100) | 40 (was 100) |
| 2 | 40 (was 100) | 40 (was 40) | 40 (was 100) | 40 (was 100) |
| 3 | 40 (was 100) | 40 (was 100) | 40 (was 40) | 40 (was 100) |
| 4 | 40 (was 100) | 40 (was 100) | 40 (was 100) | 40 (was 40) |

The table holds in claim and in cash mode, and for three announcement dates (96 cases).

| Case | Before | Now | Correct |
|---|---|---|---|
| Ranking: X holds the delisted A ($1), Y holds B (−30%) | X 100, Y 70 | X 10, Y 70 | X 10, Y 70 |
| Two estates, unequal dates, both modes | 120 | 40 | 10 × 2 + 5 × 4 = 40 |
| Late last close of $5, claim of 10 shares | 100 | 50 | 50 |

| Check | Windows | WSL |
|---|---|---|
| Full suite | 439 passed, 2 skipped | 441 passed |
| Mutations (16 new, 40 of round two) | not run as a set | 56 of 56 caught |

- **Mutations.** Cases 1 to 3 and 10 restore the two defects. Case 11 survived at first, because the replay test published its late
  close too early to expose a leak. The test was strengthened and now catches it. [Output](round3_mutations.txt).
- **Random markets.** [`fuzz_round3.py`](fuzz_round3.py), 133 markets with unequal dates: 1,064 comparisons after altering later
  records, no difference in what strategies saw or in the past ledger. Every ledger was rebuilt from trades, events and marks. 672
  claim marks were recomputed, and 48 of 61 paid claims had different dates. Three further markets were refused as ambiguous
  (membership restarting without a gap).
- **Reviewer's scripts, unchanged.** In `review_cases.py` the N1 and N2 defect assertions no longer hold, N3 and N4 behave as
  reported, and all R01 to R08 values hold. `review_fuzz.py` passes on 20 markets. Run as a script, `review_cases.py` stops at
  its first N1 assertion. That is expected.
- **Existing tests.** None was changed. New tests: `tests/unit/test_recovery.py` (155).
- **Round-two mutation runner.** It now also copies this review's evidence folder, which the new tests import. Its case 31 changed a
  statement that no longer exists, so `mutations_round3.py` runs it against the new statement.
- **Untouched:** decision and ledger clocks, reservations, confirmation, execution, `invariance.py`, data modules and metrics.

## Limitations register

| ID | Limitation | Decision |
|---|---|---|
| N3 | One ordinary delisting during a daily rebalance marks the run `execution_uncertain`, so its cost report is refused | Deferred by the owner. Resolve before 1B uses such reports |
| N4 | The strategy fingerprint depends on reference counts. Some valid strategies, and numpy parameters, are refused as "not reproducible" | Deferred by the owner. Resolve before 1B uses cost reports of callables |
| L1 | Pending buys lock all cash until confirmed. With prices published after the decision, trades fell 40 to 52% in the review's test | Accepted by the owner. Set `decision_lag` after publication |
| L2 | A membership start is taken as a new listing. If a gap causes a false presumption and the same security later rejoins the index, a recovery in the new episode is not paid on the old claim, which stays listed as outstanding | Documented. Needs stable listing identifiers in the data |
| L3 | A relisting that trades before its membership starts counts as the old episode. Use a separate symbol for an unrelated security | Documented |
| L4 | After a false presumption, dividends of the resumed stock are not credited to the claim | Documented |
| L5 | Cash mode books estimates as spendable cash and does not revise them for later closes | Legacy option, disclosed in the run |
| L6 | No sandbox for hostile code. Membership has no publication dates. A8 belongs to 1B | Accepted scope |
