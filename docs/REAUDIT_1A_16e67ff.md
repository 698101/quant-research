# Independent validation of Milestone 1A, round two

**NO-GO** for `dev/milestone-1a` at `16e67ffa511f67431845872e808488c2dd24ac91`.

The information boundary now holds: I found no look-ahead in 259 random markets and 2,071 comparisons, and the ledger
reconciles independently. One defect blocks the release. **Verified delisting proceeds are silently ignored whenever the
security's last trading date differs from the end of its index membership.** A position worth $40 stays at $100, and a
strategy that lost 90% can rank above one that lost 30%. The previous revision handled these cases correctly. The blocker
is narrow: one lookup key in `engine.py`.

## Independence
- I (Claude) wrote most of the code up to `2a99480`, including the original corrections, the metrics, the sources and
  `invariance.py`. I did not write round two (`9635665`, `16e67ff`), which Codex implemented.
- **Independently verified:** the round-two changes (R01 to R08), N1, N3 and N4.
- **Not independent:** F02, F07, F09, F11 to F13 and F15 to F18 rest on my own code. Codex closed them in the previous
  review. Here I only checked for regressions. N2 comes from my design, and I missed it before.
- N1 is a regression from a revision I wrote. To avoid favouring my own code, its expected values are hand calculations
  (shares × verified proceeds), not my engine's output.
- Codex both reviewed `2a99480` and implemented this round. Each of us has now been author and reviewer. A human check of
  N1, which needs only the arithmetic below, would be a useful safeguard.

## New findings

### N1 · High · Release blocker · Verified recovery is dropped when its date differs from the membership end
Criterion A5, accounting conservation. Regression introduced in `9635665`.

**Case.** $100 buys 10 A at $10. A leaves the index on January 9, trades for the last time on January 10, and stops. The
engine presumes a delisting. Verified proceeds of $4 per share are published on January 16. Correct final value: 10 × $4 = **$40**.

| | Final value | Outstanding item |
|---|---|---|
| `16e67ff`, claim and cash mode | **$100** | Estimate of $100, expected cash unknown, for ever |
| Same facts published before the presumption | $40 | none |
| `2a99480` | $40 | none |

- **Frequency.** I varied membership end and last trade over four sessions each. 12 of 16 combinations give $100. Only
  equal dates give $40. `2a99480` gave $40 in all 16. Index removal and last trade often differ in real data.
- **Cause.** A presumption stores the right under `(symbol, membership end)`. A verified row looks it up under
  `(symbol, last_date)`. If they differ, `settle` finds neither a right nor live shares, and returns without a message.
  ([`settle`](../qr/backtest/engine.py#L477), [presumption](../qr/backtest/engine.py#L601))
- **No workaround in the input.** Entering the membership end as `last_date` is refused when later bars exist.
- **Two estates.** The $40 reconciliation reported for R03 holds only because its fixture uses equal dates. Moving the first
  estate's last trade by one session gives **$120 instead of $40** in both modes.
- **Ranking.** Strategy X holds A, which finally pays $1. Strategy Y holds B, which falls 30%. Reported: X $100, Y $70.
  Correct: X $10, Y $70.
- **Direction of the bias.** The estimate is the last close. Real recoveries are usually lower, so results are biased upwards.
  This is the survivorship error that A5 exists to prevent.
- **Not detected by the suite.** All delisting fixtures use equal dates, and the replay check passes because nothing leaks.

**Required.** Match a verified row to the listing episode it belongs to, not to an exact date. Raise if a known row matches
neither a right nor a position that was held. Test unequal dates in both directions, both modes, with one and two estates.

### N2 · Medium · A claim ignores a later-published last close
A's last close of $5 is published one hour after the open that presumed the delisting. The strategy then sees $5, while the
claim stays at $10 until verified: NAV $100 instead of $50. The same data without a presumption is marked at $50. R08's
correction covers live positions only. `2a99480` behaved the same way. The item is disclosed in `unsettled`, so this does
not block by itself, but it touches the same code as N1 and should be fixed with it.

### N3 · Medium · Non-blocking · One ordinary delisting can make a cost report impossible
All bars are on time and coherent. A delists while a daily rebalanced strategy has an order in it. The missing bar counts as
ambiguous evidence, so the whole run is `execution_uncertain` and `cost_sensitivity` refuses it. This fails safely. However, in
a survivorship-free universe it removes exactly the strategies that meet delistings, and A6 requires their cost report.
Separate "no record because the security was presumed delisted" from contradictory records before 1B reports are used.

### N4 · Medium · Non-blocking · The strategy fingerprint is not stable
The fingerprint uses `marshal.dumps`, whose output depends on reference counts. A legitimate strategy that keeps one of its
own constants in its state changes identity when it is called. `run_cost_scenarios` then refuses it as "not reproducible" on
both stacks when the strategy is imported as a module. Run as a script, it is accepted on Windows and refused on WSL.
Parameters held in numpy arrays are refused with the same misleading message. No wrong number results. Fingerprint stable
fields (bytecode, constants, names) instead.

## Round-two findings

| ID | Result | Independent evidence |
|---|---|---|
| R01 Critical | **CLOSED** | Both histories finish at $100 in both modes. 2,071 random comparisons of everything the strategy sees, and of the ledger, with later records altered: no difference. The test detects the old defect when it is put back. |
| R02 High | **CLOSED** | Hidden dividend and proceeds absent. 38 random markets with and without records published after the final deadline: every table, assumption and flag identical. |
| R03 High | **PARTIAL** | Estates are separated and equal-date recoveries give $40. Unequal dates lose the recovery: N1. |
| R04 High | **CLOSED** | One reported share, one filled. Contradictory evidence bars a cost comparison. Side effect: N3. |
| R05 High | **CLOSED** | Mixed experiments and an alternating factory are refused. Zero-cost drag is 0. False refusals: N4. |
| R06 Medium | **CLOSED** | Return −40%, drawdown 100%, CAGR 0.6^(252/7) − 1. Downside 7.07e159, Sortino −0.7071. |
| R07 Medium | **CLOSED** | Evidence changes from 0.4055 to 0.2231 on publication. 120 random comparisons of active findings with their text: no difference. |
| R08 High | **CLOSED** for live positions | NAV 100, 100, 100, 200, 320, 320. Every live mark in the random markets equals the newest admissible close. Claims: N2. |

## Original findings

| ID | Result | Basis |
|---|---|---|
| F01, F04, F05 | **CLOSED** | Verified now, through R01, R02, R04, R08 and the random ledger replay |
| F03 | **CLOSED** | Verified now, R07. The changed test was accepted by the previous reviewer. I wrote that change, so I do not rule on it |
| F06 | **PARTIAL** | N1 |
| F08 | **CLOSED** | Verified now, R05 |
| F10 | **CLOSED** | Verified now, R06 |
| F14 | **CLOSED** | My replay used trades, events and marks only and reproduced cash, value, realised and unrealised P&L, dividends and costs in 259 markets. The marks table resolves the finding. Trades and events alone still cannot, as F14 stated |
| F02, F07, F09, F11, F12, F13, F15, F16, F17, F18 | **CLOSED**, no regression | Suite and original script. Closed by the previous reviewer; my own code |

One original control, `checks_execution_and_replay`, now stops where it expected five shares on a reported volume of two.
That is the intended effect of R04. The remediation document does not mention it.

## Architecture
- **Holds:** event order, decision and confirmation clocks, reservation of cash, visibility of positions, late actions, late
  marks, replay and conservation. This covers partial fills, legs published out of order, cancelled orders after a
  reservation, overlapping claims, splits, late dividends, both execution modes, both lags, and a stateful random strategy.
- **Does not hold:** identity of a recovery right across its two possible dates (N1).
- **Indirect leaks:** none found through reservations, rejected orders, feasibility, confirmations, evidence, valuations or
  settlements.
- **One pending batch at a time.** Several simultaneous batches cannot occur by design.
- **Reservation policy: a legitimate limitation.** With bars published an hour after a decision at the close, exposure was
  unchanged (0.977 against 0.979, and 0.959 against 0.960), but trades fell by 40 to 52% because every second rebalance was
  blocked. It slows strategies and understates their turnover and costs. Set `decision_lag` after publication. Reports
  should count blocked decisions, since `assumptions` does not mention them.

## Acceptance

| Criterion | Result | Reason |
|---|---|---|
| A1 No look-ahead | **PASS** | R01, R02 |
| A2 Decision and execution | **PASS** | Every fill follows its decision and is confirmed by the next open |
| A3 Corporate actions | **PASS** | Random splits and late dividends reconcile |
| A4 Data quality | **PASS** | R04, R07 |
| A5 Universe and delisting | **FAIL** | N1 |
| A6 Costs | **PASS** with limitation | Costs recomputed for every fill. N3 |
| A7 Reproducibility | **PASS** with limitation | Repeats byte-identical. Across stacks: prices 1.5e-14, NAV 8.9e-16. N4 |
| A8 Train, validation, out-of-sample | **Not applicable** | The frozen criteria place it entirely in 1B |

## Required before Milestone 1B
1. **Correct N1** with the tests listed there. This is the only release blocker.
2. Correct N2 in the same change.
3. Have the correction reviewed. A targeted check of recovery matching, plus the full suite, is enough.

N3 and N4 should be resolved before 1B uses cost reports of callable strategies. They do not block the start of 1B.

## Accepted limitations
- No sandbox for hostile code. Agent-written strategies need a separate process.
- Membership has no publication dates. A data gap after an index exit is presumed to be a delisting, and is reported.
- Pending buys lock all cash. Daily volume is an upper bound, not a promise of execution.
- Legacy cash mode can spend estimates. It stops if a later correction cannot be paid.
- After a recoverable zero, return statistics such as the Sharpe ratio cover only the period up to the zero.
- One archived dataset is required for strategy comparisons.

## Recommendation
**Do not start Milestone 1B.** The remaining work is one small correction and a targeted check, not another full audit.
Do not publish strategy rankings from this revision.

## Tests and reproduction
- Full suite: **286 passed** on WSL, **284 passed and 2 skipped** on Windows. The developer's figures are confirmed.
- I ran 14 of the 40 mutations, and all were caught. I did not rerun the other 26.
- Evidence under `docs/audit/131ed61` and `docs/audit/2a99480` is unchanged since it was committed in `2ddb605`.

From a clean archive of the commit, with this folder's files copied to it:
```
PYTHONPATH=. python -B docs/audit/16e67ff/review_cases.py
PYTHONPATH=. python -B docs/audit/16e67ff/review_fuzz.py 0 60
```
Assertions N1 to N3 in `review_cases.py` state the defects, so they fail once corrected. Output:
[evidence](audit/16e67ff/evidence.txt). Scripts: [cases](audit/16e67ff/review_cases.py), [random markets](audit/16e67ff/review_fuzz.py).
