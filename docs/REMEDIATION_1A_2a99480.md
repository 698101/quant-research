# Milestone 1A · Second remediation round

**NOT APPROVED.** Codex implemented this round after delivering the [independent NO-GO](REAUDIT_1A_2a99480.md)
on `2a99480dea42e857b0efbb1982f43d4cb1644736`. The original four evidence files were preserved in
`2ddb605` before development. Implementation checkpoint `9635665` awaits independent validation by Claude.
All dispositions here are implementer results. Milestone 1B remains frozen.

## Remediation matrix

Each row identifies the archived function in [review_cases.py](audit/2a99480/review_cases.py).
Test selectors refer to [round-two regressions](../tests/unit/test_round2.py) unless specified.
Numbers refer to [mutation cases](mutations_round2.py), numbered from one.

| Original / re-review | Cause and financial invariant | Correction and original counterexample outcome | Regression / mutations | Remaining limit |
|---|---|---|---|---|
| F01, F05, F06 / R01 critical · A1 | The daily deadline was used to construct earlier decisions. Decision state must be measurable at submission. | `timing` now yields identical confirmed $100 cash, $100 reserved, no visible A, no B order and $100 terminal NAV for both late volumes. Prior NAV was $200 or $100. Both modes confirm on the inclusive decision boundary. Unconfirmed exits leave the same observable old holding. Freeze the pre-confirmation book for pending batches and replay at two cutoffs with a fixed session horizon. | `confirmation`, `reserved_and_exit`, `prefix_detects`, random invariance. 1, 6, 12, 14, 15, 26–29 | A pending buy conservatively locks all cash until resolution. One batch per session. |
| F04, F06 / R02 high · A1 | Full-history checks and terminal items disclosed unpublished outcomes. | `terminal` retains $100 NAV without the hidden $20 dividend or $30 recovery. Withheld post-delisting bars no longer abort the historical prefix. Expose unpaid dividends only once announced. Refuse an affected late split when revealed. | `terminal_hidden`, F04 and F06 controls. 7–9, 13, 30 | Source identity and retrospective validation are research metadata. Supply valid input schemas. Membership has effective dates only. |
| F06 / R03 high · A5 | One slot per symbol conflated live and historical lots. Each estate must receive its own entitlement once. | `recovery` now buys 10 then 5 shares in both modes. Verifying only the newer estate pays $20, leaving the old 10-share right outstanding. The two-estate case pays 5 × $4 plus 10 × $2 and finishes at $40 with realised loss $160. Two $100 cash estimates receive separate −$80 corrections. The former single-episode $80 downside exposure is represented by an outstanding estimate before verification. | `two_estates`, `combined`, legacy shortfall refusal. 13, 14, 24, 25, 31 | Use stable instrument identifiers and distinct episode ends. A vendor gap can cause a presumption. The engine keeps that assumption visible. |
| F05 / R04 high · A4, A6 | A stated cancellation treated contradictory OHLC as conclusive evidence, and prior volume alone allowed an impossible size. | `execution` now fills **1 of 10** at $10 against one reported share. Sell-funded rotation with bad A low still yields a diagnostic $100 path versus clean $200. The invalid run is marked uncertain and barred from cost reports. A separate three-share sale funds only three B shares. Use one net target per instrument, reject duplicate demands and enforce both decision participation and session feasibility. | `liquidity`, `single_net_order_and_capped_sell_funded_buy`. 4, 10–12, 32–33 | Daily totals give an upper bound. A diagnostic path must never be ranked. |
| F08 / R05 high · A6 | Factory names collided and a repeated first path missed alternating state. Equivalent inputs must differ solely in costs. | `scenarios` rejects the mixed A/B report and alternating factory. Identically named closures get distinct digests. Separate callable experiments cannot be combined. Replay every scenario in reverse order, compare all tables and enforce zero-cost equality. Paired drag is 0 versus the former 150 percentage points. | `provenance`, F08, randomized scenario order. 16–17, 34 | Code and initial-state fingerprints are environment-local. Trusted callbacks must be self-contained. Separate processes remain required for autonomous strategies. |
| F10 / R06 medium · metrics | Permanent ruin was assumed even for zero-valued rights. Squared shortfalls overflowed. | `combined_and_metrics` yields NAV 100, 100, 100, 0, 0, 20, 60 in both modes. Engine report gives −40% return and 100% drawdown. The independent ledger ties. Scale shortfalls before squaring. Downside is 7.071067811865476e159 and Sortino −0.7071067811865475. | `combined`, `downside`, original ruin/peak tests. 5, 18–19, 24–25, 35 | Standalone value series require explicit `allow_recovery=True` for recoverable zeros. Mean/dispersion and turnover/exposure use the prefix through first zero. |
| F03 / R07 medium · A4 | The same check and date retained stale numerical evidence across epochs. | `quality` resolves log(150/100) = 0.405465 when $120 arrives and records log(150/120) = 0.223144. Gap details omit future resolution times. The accepted F03 test is preserved. | `evidence`, randomized quality prefixes. 3, 22, 36 | The complete report contains retrospective resolution columns. Decisions consume active eligibility. |
| F04 / R08 high · A3, A4 | Marking examined the current row only. A stale reference understated wealth and rejected a valid action. | `delayed_mark` preserves the $100 past and advances to $200 once $20 is available. A $12 dividend credits $120 on ten shares. Select the newest visible coherent close at open and accounting cutoff, translated through known splits. | `forward_mark`, `combined`, F17. 23–25, 37 | A stale raw mark can overstate or understate ex-date wealth during a gap. The ledger flags staleness. |

The seven original partial findings are F01, F03–F06, F08 and F10. The eleven earlier closures remain regression
controls. F02 and F16 cover stale volume and genuine reversals. F07 covers the next-open lag guard. F09 covers
peak duration and ruin. F11–F13, F15 and F18 cover parsing, truth, boundary events, calendar and generator identity.
F14 and F17 cover replay and missing-session action basis. Mutations 2, 20–21 and 38–40 additionally exercise
byte verification, links, calendar, logical truth, pending split quantities and membership endpoints.

## Governance and implementation boundaries

The **founder policy change** makes `unverified="claim"` the default. Episode isolation, entitlement preservation
and prospective dating are correctness fixes under both policies. Claims are recorded in marks with status
`claim` and the estate's last session. Their value is outside decision capital. Legacy cash may be invested
once recognised and can force refusal when a later downward correction exceeds available cash.
The [design](DESIGN_1A.md) specifies clock order, units and accounting identities.

The reviewer scripts assert historical defects. I invoked all eight original functions unchanged and each stopped
at a former defect assertion. The explicit corrected oracles in the new tests establish outcomes beyond the first
failed assertion. Two qualifications matter. In R04 quarantine preserves the diagnostic cancellation path.
In R06 generic input remains strict, while engine reporting supplies the recoverable-zero policy.

I changed old default-cash tests to request legacy cash explicitly, retained the published-but-unpaid dividend
amount under its accurate label, and replaced the oversize disclosure assertion with a quantitative bound.
Two strict random seeds now execute four trades under reservation. Both four-trade ledgers are replayed and a
second flag-only run of each must meet the original five-trade floor. The seed 9 perturbation now creates an
impossible dividend under the updated mark. It must raise and a second run bounds only future dividend values
while retaining the complete historical comparison.

## Validation and reproduction

Run from the pinned repository root with the test dependencies installed. Use `python -B -m pytest -q`,
`python -B docs/mutations_round2.py` on Linux, and `python -B -m docs.verify_round2 windows.npz` on Windows.
On WSL pass two filenames to the last command, first the new WSL snapshot path and second the Windows archive.
Store snapshots outside the repository. Compare strategies on one archived dataset, even when two independent
regenerations pass portability checks.

| Environment | Full regression | First timed run of 125 sessions, two symbols, 66 trades |
|---|---|---|
| WSL Python 3.14.4 / pandas 2.3.3 / NumPy 2.3.5 | 286 passed in 162.96 s | 0.452 s |
| Windows Python 3.13.0 / pandas 3.1.1 / NumPy 2.5.4 | 284 passed, two link skips, three warnings in 173.69 s | 0.410 s |

Repeated simulation table CSV bytes matched within each environment. Cross-stack maximum relative differences
were 1.53e-14 over 4,304 OHLC rows, 1.24e-14 over four action values and 8.89e-16 over 125 NAVs, rounded up.
Dates, publication instants, symbols, volumes and trade quantities matched exactly. Tolerances were 1e-12 relative
and 1e-14 absolute. Cache keys differed. Timings are single observations. Callable scenario checks require 2m
simulations for m multipliers, previously m+1. Replay requires two simulations per cut plus the original.
Snapshots retain per-session decision inputs. A long run of missing prices may require repeated backward scans.

The WSL runner detected **40/40** isolated mutations, including the 25 original families adapted to current
statements and all three supplementary mutations from the re-review. A collection error or missing replacement
fails the driver. [Per-case output](round2_mutations.txt). Windows warnings came from the installed pytest
plugin and two existing copy-on-write probes. Link rejection ran on WSL.
