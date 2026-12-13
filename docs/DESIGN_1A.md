# Milestone 1A: design decisions, assumptions and limitations

The scope comes from the frozen `docs/QUANT_MILESTONE_1.md` and `docs/objective_1a.txt`, which are copies of the
orchestrator repository's versions. This file records the decisions made while implementing that scope. It does
not extend it.

**Revised after the audit of `131ed61`** (`AUDIT_1A_131ed61.md`). The corrections and the reasons are in
`REMEDIATION_1A_131ed61.md`. Corrected behaviour is described here directly, and the section "Information boundaries" states
the invariants that tie it together.

## Round two temporal model

The accounting book reconstructs economic events for each session using a bounded reconciliation window.
The decision book takes the last confirmed batch plus known opening flows. Daily evidence can resolve the
economic book after the callback timestamp. Each decision uses the confirmed copy captured before
reconciliation when the batch remains unresolved. This is a daily event sequence with at most one outstanding
batch per decision. It requires no intraday order book.

| Clock | Rule |
|---|---|
| Economic event | Splits adjust live quantity, pending target and prior-volume reference at the open. Cash dividends use the prior holder in the ex-date basis. |
| Publication | UTC instants are inclusive. A late split affecting a position or order invalidates the run once observed. A delayed dividend retains ex-date shares and reference. |
| Recognition | Apply splits, due dividends and verified settlements in that order at the open. A verified negative cash correction that cannot be funded stops the run. |
| Decision and submission | Close plus lag, strictly before the next open. Capture prices, eligible set, positions, confirmed cash, reservations, rights, target vector and executable intentions in `snapshots`. Submit at the decision timestamp. |
| Execution | Next raw open or close, with one net order per instrument. Sells fund buys within that batch. Daily evidence tests physical feasibility. |
| Confirmation | A batch confirms at the latest participating bar publication, capped at the next open. Unavailable legs expire then. The whole cash-linked batch is atomic. Orders, trades and events carry `confirmed_at`. |
| Valuation | Close economic holdings and cash reconcile through the following open. Adopt late coherent closes prospectively and only if newer than the existing mark. Translate through known splits. |

Pending buys reserve the full confirmed balance against gaps and fees. Spendable cash is `cash - reserved_cash`.
Pending symbols cannot be targeted again until resolved. Blocked target requests remain visible in the snapshot.
An unconfirmed sale contributes no cash. The ex-post decision to presume delisting also waits for the evidence
deadline. Even a legacy estimate cannot fund trades in the session that established the presumption.

Use stable instrument keys in the symbol column. Each terminal lot is identified by instrument and **listing episode**:
the sessions from one membership start up to the next. Membership end, last trading date, presumption, announcement and
settlement are separate dates, and none of them identifies the lot. A verified row belongs to the episode that contains
its last trading date. A presumption detaches the entire live lot into a right with fixed shares, estimate, original
basis and mark source. A new listing may trade while several earlier claims remain. Resumed data alone cannot reverse a
presumption. A verified row for a held lot that can reach neither the lot nor its right stops the run.
For an index exit followed by continuous trading the live position follows the ordinary eligibility policy.
Supply separate instrument keys for unrelated securities sharing a ticker. Use one verified row per episode.
Duplicate settlement rows and contradictory same-listing coverage fail closed. Explicit-only mode requires
resolution before carrying an ambiguous live lot through re-entry.

Claim valuation adds q × estimate to holdings and q × (estimate − basis) to unrealised P&L. On verification,
remove the claim, credit q × proceeds and realise q × (proceeds − basis). Legacy cash mode books the estimate
at presumption and subsequently adds q × (proceeds − estimate) to cash and realised P&L. Claims never receive
new listing actions. A claim's estimate follows the newest coherent close of its own episode from the first ledger cutoff
after publication, in the share basis of the claim. This never changes cash. Booked cash estimates are not revised, and
the run says so. Payments after resumed trading are converted through the splits since the presumption. Use `status` and
`episode` to separate claim marks from live marks for the same symbol, and to pair a claim with its payment.

## Information boundaries
1. **Decisions.** Everything used at `decision_time` was published by then: bars, actions, quality findings, proceeds.
2. **Ledger.** Fills, cash, positions, marks and settlements of session i depend only on records published by the open of
   session i+1, the session's *evidence deadline*. A daily bar appears after its session, so the fill at an open can be
   confirmed only afterwards. Nothing published after the deadline can create, cancel or reprice it.
3. **Quality.** The findings active at t on the full history equal those computed from the records published by t.
4. **Replay.** `qr.backtest.invariance.check_prefix_invariance` tests 1 to 3 for any strategy: it preserves the session horizon and reruns independently at the decision and next-open cutoffs.
   It compares snapshots and ledger tables. A diagnostic available only to the caller is outside callback replay. Use it on every strategy before trusting a result.

**What this does and does not protect against.** A callable strategy gets detached copies of the visible records and no
reference to the dataset, so it cannot read the future *by accident*. This is not a sandbox. Python code in the same
process can reach other objects on purpose (frames, the garbage collector, files), and a strategy can bring knowledge of the
future with it (hard-coded dates, a closure over the data, a model trained on later data). The replay check does not see
that either. Untrusted or agent-written strategies need a separate process that receives only the detached context. That
runner does not exist yet, and is required before agents may submit strategies.

**Publication dates that the data does not have.** Membership rows carry no announcement date and are assumed known on their
effective dates. Delistings without `available_at` are assumed known at the settlement open, and the result says so.

## General principles
- **Fail closed and never repair data.**
  - Structural violations raise. These are the ones that would make look-ahead possible or results ambiguous:
    schema errors, naive timestamps, missing `available_at`, duplicate bars in `MarketData`, and bars available
    before their own close.
  - Data defects are preserved and reported by `qr.data.quality`. These are NaN or non-positive prices, gaps,
    jumps and stale series.
- **Determinism.**
  - Sorts are stable (`mergesort`) on explicit keys.
  - Datetimes are normalized to nanosecond resolution: pandas 3 infers other units, and this keeps output
    identical across pandas 2.3 and 3.x.
  - There is no wall-clock time and no unseeded randomness.
- **Compatibility.**
  - Tests run on two stacks:
    - The sandbox stack: Python 3.14.4, pandas 2.3.3, numpy 2.3.5.
    - The Windows development stack: Python 3.13, pandas 3.1, numpy 2.5.
  - Both must pass.

## Time model (task 1)
- **Calendar.**
  - A `date` is the exchange-local session date: tz-naive, at midnight. Instants are tz-aware UTC.
  - The `TradingCalendar` has a weekday mask, explicit holidays and open/close local times. Its default is
    New York, 09:30 to 16:00.
  - DST is handled through the tz database, and ambiguous or nonexistent local times raise.
  - There are no built-in holiday rules and no half-days (a documented milestone 1 limitation).
- **`available_at`.**
  - This is when a bar becomes knowable: session close plus an optional non-negative publication lag. It must
    be at or after the session close.
  - A point-in-time view at `as_of` returns exactly the bars with `available_at <= as_of`. The boundary is
    inclusive.
- **`LookAheadError`.** It is raised when the requested `end` is after the `as_of` local date, or when the range includes a
  session later than the last visible one. An open-ended request returns only the knowable bars. If one symbol is published
  later than the others, it is simply absent from the result: raising would reveal that its bar exists.
- **Views are detached.** `PointInTimeView` copies the visible rows and holds no reference to `MarketData`.

## Corporate actions and adjusted prices (task 1)
- **Inputs.**
  - A split's `value` is the share ratio new/old, effective at the open of `ex_date`.
  - A dividend's `value` is cash per share in the share basis in force on `ex_date`.
  - When a split and a dividend share an ex-date, the dividend is applied first in the price factor, using the
    post-split basis.
- **Backward adjustment.** Bars dated before ex-date e are multiplied as follows:
  - Split ratio r: price × 1/r, volume × r.
  - Dividend D: price × (1 − D/P), where P is the last raw close before e, expressed in e's share basis
    through every split after that close, up to and including e (also splits on sessions without a bar).
  - The adjusted return on the ex-date is therefore P_e / (P − D). This is the conventional
    "dividend reinvested" adjusted close.
  - Undefined factors raise rather than being skipped: a missing or non-positive prior close, or D ≥ P.
- **Point in time.** An action affects adjusted prices at `as_of` only if it was announced (`available_at <=
  as_of`) and is effective (the `ex_date` session open `<= as_of`). A late announcement leaves earlier views
  unadjusted.
- **Raw versus adjusted.** Raw OHLCV columns are never altered. Adjusted values live in separate `adj_*`
  columns. Fills and sizing (task 4) must use raw prices.

## Adjusted prices versus economic returns (owner clarification, 2026-12-09)
- **Two different quantities.**
  - Vendor-style dividend-adjusted closes give a return on the ex-date of P_e / (P - D).
  - The exact economic holding-period return of a share, with the dividend received as cash, is (P_e + D) / P.
  - These differ, so adjusted-price returns are **not** described as realised portfolio returns.
  - With splits only, the two coincide.
- **Uses.**
  - Adjusted prices are for **signal generation only**.
  - Execution, position sizing and portfolio valuation use **raw tradable prices**.
- **Dividends in the backtester (task 4).**
  - **Entitlement:** shares held at the close of the session before the ex-date earn D per share, with D in the
    ex-date share basis. A split on the same ex-date is applied to the share count first.
  - **Payment timing:** cash is credited at the ex-date open. Pay dates are not modelled. No interest is earned
    on cash, so this has no valuation effect, but the cash becomes usable earlier than in reality. This is a
    limitation.
  - **Reinvestment:** dividends are never reinvested automatically. They stay as cash unless a strategy's
    target weights deploy them.
  - **No double counting:** portfolio value = sum(shares × raw price) + cash, where cash includes dividends.
    Adjusted prices never enter valuation.
  - Withholding taxes are not modelled.
- **Point in time.** Adjustments remain point-in-time: an action affects adjusted prices only once announced
  and effective.

## Data sources, cache and reproducibility (task 2)
- **Interface.** `PriceSource.load()` returns `SourceData`: canonical bars, actions, optional membership, a
  `Provenance` record and, for synthetic data only, `truth` (typed tables with their own fingerprint). Sources never fill, drop or repair observations.
- **CSV ingestion is strict.**
  - The input must be UTF-8 with an exact header. Unknown, duplicate or missing columns raise, as do ragged rows.
  - Dates must be `YYYY-MM-DD`. Instants must be ISO 8601 with an explicit offset.
  - Numbers must be plain decimal or exponent notation, or `inf`. Tokens such as `1_000` or ` 1` raise.
    The whole field must match, so a trailing newline or a non-ASCII digit raises too.
    Missing values are an empty field, `NA`, `NaN` or `nan`, and are kept as NaN.
  - Floats are parsed with Python's correctly rounded `float()`, so a `repr` round-trip is exact.
  - Bar availability comes from an `available_at` column or an explicitly declared `publication_lag`. Giving
    both, or neither, raises.
  - Corporate-action announcement times come from `announced_at` or an explicit `action_known_at="ex_date_open"`.
- **Synthetic generation.**
  - The model is geometric Brownian motion in economic terms, with known log returns `r_t`, so that
    (P_t + D_t) × ratio_t / P_{t−1} = exp(r_t) holds exactly. The data include splits, dividends (given as a
    yield on the prior close), listings and delistings.
  - A requested listing or delisting is recorded in membership and truth even on the first or last session.
  - Injected defects are listed in `truth["events"]`: missing bars, value overrides (NaN or invalid), exact
    duplicates, stale runs, unexplained jumps, and availability shifts.
  - Each symbol has an independent PCG64 stream keyed by (seed, SHA-256 of the symbol).
- **Fingerprints.** Two levels are kept separate.
  - **Logical:** `content_fingerprint` hashes canonical values (float64 bits with −0.0 and NaN normalised,
    nanosecond timestamps, UTF-8 strings), independent of file format.
  - **Byte:** file `sha256` is guaranteed only within one pinned environment. Parquet embeds the writer
    version; pandas metadata is stripped.
- **Cache.**
  - There is one directory per cache key: the SHA-256 of the source name, descriptor and format version. CSV
    descriptors include input-file hashes.
  - Entries are written atomically.
  - Every load re-verifies file hashes, the manifest's file names, and the content and truth fingerprints. Only regular
    files inside the entry are read (no links), and the verified bytes are the parsed bytes.
  - The manifest lies beside the data. It detects corruption and accidental changes; it does not prove origin.
  - Synthetic cache keys include the generator's identity (algorithm version, numpy version, digest of a numeric probe),
    so one key never stands for two exact contents.
- **Measured cross-environment result (2026-12-09).** Ten years, 4 symbols, about 9,500 bars, compared between
  Windows (Python 3.13, numpy 2.5.4, pandas 3.1.1, pyarrow 25) and the sandbox (Python 3.14.4, numpy 2.3.5,
  pandas 2.3.3, pyarrow 23).
  - Identical: structure, symbols, dates, timestamps, volumes and NaN positions. This shows the random draws
    are identical.
  - Prices differ by at most 1.9e-14 relative (up to 156 ulps) because `exp` differs between numpy builds.
    Logical fingerprints and file hashes therefore differ across the two environments.
  - Within one environment the output is byte-identical.
  - Cross-environment equivalence is checked with `compare_logical(rtol=1e-12)` and a golden-value test.
  - **Owner-approved A7 contract:** byte-identical results within one pinned environment, 1e-12
    relative tolerance across environments, and one archived dataset (compared by fingerprint) for all strategy comparisons.

## Data quality engine (task 3)
- **Separation of duties.**
  - `assess()` only reports. It never repairs, interpolates, fills or drops data. `report.bars` is the canonical
    copy of the input, and each finding's `row` indexes it.
  - Diagnostics run before strict construction, so duplicates, early availability and missing `available_at`
    are reported rather than raised. `MarketData` still rejects them.
- **Severity and cause.**
  - Severities run from `info` through `warning` and `error` to `critical`.
  - A large move is not an error by itself:
    - A move explained by a recorded split or dividend is `info` (`explained_by_corporate_action`).
    - An unexplained move is `warning` (`unexplained_jump`: suspicious, cause unknown).
    - A jump reversed by the next return (`spike_reversal`) and OHLC frozen at the previous close while volume is
      reported (`stale_prices`) are `error`, but *heuristic*: real markets can produce both.
  - **Only structural defects are excluded by default**: records that cannot be true whatever the market did, such as
    NaN, non-positive or incoherent prices. Heuristic errors are flagged. Excluding them is a trading rule, which has to be
    chosen explicitly and tested.
  - Frozen prices with zero volume are `no_trading_run` (`warning`): possible illiquidity or a halt, not
    presumed wrong.
  - Zero volume on its own is not reported; zero volume with a price change is a `warning`.
- **Jump threshold.** A jump is |economic log return| > max(0.15, 8 × robust sigma).
  - The return is computed between consecutive valid closes. All known splits and dividends between the two are
    replayed in order, including those on sessions without a bar.
  - The robust sigma is 1.4826 × the median |return| of the trailing 60 returns. It is used once 20 trailing
    returns exist, and uses trailing data only.
  - Measured result: 130,450 clean simulated bars (50 symbols, 10 years, 20% annual volatility) produced zero
    findings.
- **Expected sessions.**
  - With membership, these are the calendar sessions inside each membership interval, clipped to the dataset's
    date coverage. Without membership, they are the sessions between a symbol's first and last bar, which cannot
    detect missing data before the first bar or after the last.
  - Calendar holidays are never expected.
  - If no symbol has data for a session where at least two symbols were expected, one dataset-level
    `calendar_session_no_data` finding is reported (possibly an unlisted holiday) instead of per-symbol gaps.
  - Pre-listing and post-delisting periods are outside membership and are not gaps.
- **Point in time.**
  - Every point-in-time finding has `known_at`, the earliest instant it was detectable with information
    available then:
    - a bar's own `available_at`;
    - the bar completing a stale run (later volume can turn a `no_trading_run` into `stale_prices` only from then on);
    - the next bar, for a spike reversal;
    - the first later-session data anywhere, for a missing bar;
    - the later of the action's availability and the first bar on or after the ex-date, for dividend checks.
  - Findings that can stop applying have `resolved_at`. Examples are a bar published late (missing until
    published) and an unexplained jump, which becomes `jump_explained_late` when the action is announced.
  - A bar or action published late starts a new *epoch*: the checks are evaluated again from that instant with the enlarged
    information. Verdicts of earlier epochs keep their dates.
  - Eligibility at t uses only findings with `known_at <= t < resolved_at`.
  - Randomised tests compare every active finding on the full history with a fresh assessment of the records published by t,
    with gaps, defects, splits, dividends and late publication, for static and point-in-time universes.
  - Retrospective diagnostics need the whole history: `member_without_data`, `action_without_bars`,
    `membership_non_session`, `calendar_session_no_data` and similar. They have no `known_at`, can stop a run,
    and are refused as `exclude` policies.
  - Evidence that a session is overdue comes only from later sessions. Staggered publication times across
    symbols on the same day are therefore not gaps.
  - Out-of-order publication is reported as `availability_out_of_order` and handled by the epochs above.
- **Policies.** `QualityPolicy` maps each check to `stop`, `exclude`, `flag` or `ignore`.
  - Defaults by severity: critical is stop, error is exclude, warning and info are flag.
  - `exclude` makes a symbol ineligible from `known_at`, never retroactively. Ineligibility lasts until
    `resolved_at`, or for `exclude_for_sessions` sessions if set; otherwise it is indefinite.
  - `QualityDecision.exclusions` is the audit record: finding id, symbol, check, start, end and detail.
  - `raise_on_stop()` fails closed.
- **Universe (A5).**
  - With membership, eligibility uses the interval containing the decision date. Future delistings do not
    affect earlier dates, delisted symbols remain in history, and a date with no members gives an empty
    eligible set.
  - With no membership data, eligibility raises `UniverseUnknownError` unless `allow_static_universe=True`. In
    that case the report is labelled `static universe: BIASED`.
  - Membership intervals are assumed to come from a point-in-time source; an interval's end is used only for
    dates on or before it.

## Backtesting engine (task 4)
- **Interface.** The engine is strategy-agnostic and imports no broker code.
  - `run_backtest(data, targets, config, membership=, quality=, delistings=, target_kind=)`.
  - `targets` is either:
    - a frame of complete target portfolios per decision date, as weights (each >= 0, summing to <= 1) or as
      shares. Absent symbols mean 0; NaN is refused.
    - a callable receiving a `DecisionContext`: decision time, eligible symbols, positions, cash, value,
      decision prices, and `view`, a point-in-time `MarketData` view. It returns target weights, or None for
      no rebalance.
  - A precomputed frame cannot be checked for look-ahead. Such runs carry the assumption "precomputed targets: their
    point-in-time provenance is not verified". Use a callable for anything that will be compared or ranked.
- **Timeline of each session.**
  - At the open, in order: splits, then dividends, then delisting settlements, then next-open fills.
  - At the close: next-close fills, then marking to market and the identity checks.
  - At the close plus `decision_lag`: the decision.
  - `execution_time > decision_time` is enforced for every order, and a lag that does not end before the
    next session's open is rejected in both execution modes. Otherwise events at that open would be missed.
- **Information rules.**
  - **Sizing:** target shares = floor_lot(w × V_dec / P_dec).
    - P_dec is the latest coherent raw close with `available_at <= decision_time`, converted to the current share
      basis through the splits announced by then.
    - V_dec is cash plus holdings at those prices.
  - **Volume cap:** the participation cap applies to the *decision bar's* volume. The execution day's volume,
    close, high and low are never used to decide or size the order, or to price it.
  - **Fill price:** the raw open (or raw close) of the execution session.
  - **Admissible execution record.** A fill needs evidence that a trade was possible: a bar published by the evidence
    deadline, finite positive OHLC, low <= open and close <= high, and volume > 0. Otherwise the order stays `unfilled`
    with the reason. No quality policy can override this, so flagging a defect never makes it tradable.
  - A coherent but suspicious price remains executable and is reported by the quality engine.
  - The single net order shares one daily volume budget across exit and target instructions. Reject duplicate target
    symbols. Clip the fill to reported volume in lots after the decision-based cap. A reliable zero means no trade.
    Missing or contradictory evidence sets `execution_uncertain` and excludes the diagnostic run from cost comparisons.
  - **Marks** need a published, coherent bar; zero volume is acceptable. Otherwise the last mark is kept and is `stale`.
- **Order handling.**
  - Sells execute before buys, symbols in sorted order.
  - Buys that exceed cash, including costs, are scaled down together and rounded down to whole lots. If minimum
    commissions still leave a shortfall, one lot at a time is removed from the largest buy. Clipped orders are
    `partial`, with reason `insufficient cash` or `volume cap`.
  - Remainders are not carried over; the next decision re-targets.
  - Long-only: no short sales, no leverage, cash never negative.
- **Costs.**
  - Per fill:
    - commission = max(min, per_share × |q| + bps × notional);
    - half-spread = bps × notional;
    - slippage = bps × notional;
    - all three are scaled by `cost_multiplier`.
  - `run_cost_scenarios` runs 0×, 1×, 2× and 3× as independent full simulations from the initial cash.
    - It takes a target frame or `strategy_factory(seed)`, which must build a new strategy for each scenario with the same
      seed. A strategy instance is refused, and so is a factory that returns the same instance twice.
    - Hash factory and callback code, initial parameters, defaults, closure cells, supported generator state and seed.
      Replay every callable scenario in reverse order and require equal paths for zero fees. Reject unsupported state.
      Callable comparisons require one shared in-memory experiment token, even for identical digests.
      The token stays outside deterministic tables. A report cannot mix separately reconstructed callable batches.
      Data, calendar, quality policy, delistings and non-cost configuration must also match.
      The Python code digest is local to the pinned stack. Trusted callbacks must avoid mutable shared dependencies.
  - `cost_addback_value` = net value + cumulative costs. This is accounting attribution, not a cost-free
    portfolio. The gross portfolio is the 0× simulation (see "Performance metrics").
- **Amended in task 5.** `gross_value` was renamed `cost_addback_value`, and the misleading `gross_return` was
  removed. 0× joined the default scenarios. Turnover, exposure and returns with a zero denominator (after a
  complete capital loss) are NaN instead of 0. Fills, sizing and accounting are unchanged.
- **Corporate actions.**
  - **Splits:** shares × r and average cost / r at the ex-date open, so no P&L is created. Pending orders are
    scaled the way a broker adjusts open orders. Fractional shares created by a split are kept, with no cash in
    lieu.
  - **Dividends:** credited once at the ex-date open, on shares held at the prior close and after any same-day
    split. Shares bought at the ex-date open are not entitled.
  - **Announced after the ex-date open:**
    - Dividend: the ex-date holding is entitled, and the cash is booked at the first open after the announcement, even if
      the shares were sold meanwhile. Until then neither cash nor value contains it. This understates value for a
      while, but it never spends money nobody knew about.
    - Split: if a position or an order is affected, the run stops with `UnobservableActionError`, because the share count
      is unknowable. Correct the announcement time or exclude the symbol.
  - A dividend that is not below the last price stops the run.
- **Delisting.**
  - **Explicit evidence:** a `delistings` row settles at the first open after `last_date` at which it is known
    (`available_at`).
  - **Presumption:** a held symbol whose membership has ended and that has no bar for the session by its evidence deadline is
    presumed delisted at that session. Later bars do not undo this. A vendor gap right after an index exit looks the same at
    that time, so every presumption is recorded as an assumption. `infer_from_membership=False` turns it off.
  - Bars that continue after the membership end mean an index exit: the position is sold as ineligible.
  - **Proceeds** are verified proceeds once known. Until then `DelistingPolicy` gives an *estimate*:
    - `last_close` (the frozen-spec default) or `recovery` with a fraction, where 0 is a total loss;
    - `unverified="cash"` (legacy opt-in) books the estimate as cash. `"claim"` keeps it apart in
      `delisted_claims`: valued, but neither spendable nor tradable until proceeds are verified. The founder selected `"claim"` as the default.
    - Verified proceeds that arrive after an estimate was booked are applied as `delisting_true_up`. The run stops if the
      difference has already been spent.
  - The strategy cannot exit earlier on knowledge of the delisting.
  - **End of sample:** known pending settlements, announced unpaid dividends, claims, cash estimates and positions whose membership has just ended are
    listed in `BacktestResult.unsettled`, and the terminal value is flagged.
  - Without any delisting information, a symbol whose bars stop stays at its last mark, flagged as stale.
- **Quality integration.**
  - Stop findings refuse the run.
  - At every decision time, symbols that are excluded or not members are ineligible: new buys are `rejected`.
  - Held ineligible positions are exited at the next execution. This is checked every session, including
    sessions without new targets. `ineligible_action="hold"` freezes them instead.
  - A `QualityDecision` computed for other data or with another calendar is refused.
- **Accounting identities, checked every session.** A violation raises `AccountingError`.
  - V = cash + holdings.
  - V − V0 = realised + unrealised + dividends − costs. Realised P&L includes delisting settlements, and average
    cost excludes transaction costs.
  - Cash ≥ 0 and shares ≥ 0.
  - `BacktestResult.marks` records for each held position and session the shares, average cost, mark, its source session and
    publication time, and its status (`close`, `stale`, `claim`). Trades, events and marks replay the whole ledger,
    including unrealised P&L.
  - Tests also check that cash equals the initial cash plus all trade, cost, dividend and settlement flows.
- **Ground truth.**
  - With zero costs, the daily value change of a held synthetic position equals holdings × (exp(r_t) − 1),
    including on split and dividend days.
  - A future-data perturbation test changes every price after a cut date (and the execution day's close and
    volume). Orders decided up to the cut, trades executed up to the next open, and values up to the cut all
    remain identical.
- **Performance.** Every decision copies the visible history, which is the price of isolation: about 8 ms per decision at
  130,000 bars. A callable on 50 symbols over 10 years takes about 25 s (2 s before the audit).

## Performance metrics (task 5)
- **Notation.** V_0 is the initial capital, V_t the portfolio value after period t, n the number of return
  periods, P `periods_per_year` (default 252), and r_t = V_t / V_{t−1} − 1 the simple return.
- **Backtest sample.** No trade can execute in the first session, so its closing value is the initial capital and
  serves as V_0. The n = D − 1 return periods are sessions 2 to D.

| Metric | Formula | Undefined (NaN) when |
|---|---|---|
| Total return (geometric) | V_n / V_0 − 1 = ∏(1 + r_t) − 1 | n = 0 |
| CAGR (geometric) | (V_n / V_0)^(1/years) − 1; −1 after a complete loss | n = 0, or too large to represent |
| Annualised mean return (arithmetic) | mean(r_t) × P | n = 0 |
| Annualised volatility | std(r_t, ddof = 1) × √P; zero is a valid value | n < 2 |
| Sharpe | mean(r_t − f_t) / std(r_t − f_t, ddof = 1) × √P | n < 2, or zero volatility of excess returns |
| Downside deviation | √(mean over all n of min(r_t − m_t, 0)²) × √P | n = 0 |
| Sortino | mean(r_t − m_t) / per-period downside deviation × √P | n < 2, or zero downside deviation |
| Maximum drawdown | max_t (1 − E_t / max_{s ≤ t} E_s), a positive fraction | n = 0 |
| Calmar | CAGR / maximum drawdown, over the whole sample | no drawdown |
| Turnover, two-way | Σ_t (buys_t + sells_t) / V_{t−1}, divided by years; one-way is half | n = 0 |
| Exposure | mean over periods of holdings_t / V_t at the close; periods ending with V = 0 excluded | no period ends with capital |
| Time in market | share of periods that end with holdings > 0 | n = 0 |
| Hit rate | periods with r_t > 0, divided by periods with r_t ≠ 0 | no non-zero returns |
| Hit rate, all periods | periods with r_t > 0, divided by n | n = 0 |

- **Annualisation.** years = n / P by default. `time_basis="calendar"` uses the elapsed days between V_0 and V_n
  divided by 365.25, and affects CAGR, Calmar and turnover. Volatility, Sharpe and Sortino always scale with P,
  which assumes serially uncorrelated returns.
- **Rates.** The risk-free rate f and the minimum acceptable return m are annual effective rates, converted with
  (1 + R)^(1/P) − 1. A per-period Series with exactly the returns' index can be given instead. Both default to 0.
- **Drawdowns.**
  - E is the portfolio value itself, not the recompounded returns. It starts at the initial capital, so a loss in the first
    period counts, and it runs to the last valuation, also after a complete loss.
  - An episode runs from the last observation at the peak to the first period back at that peak (relative tolerance 1e-12).
  - If the peak is not regained, the episode is marked unrecovered, its duration runs to the last observation, and
    the time to recovery is undefined.
  - The report gives the deepest episode, the longest episode and the current drawdown. All episodes are in
    `MetricsReport.drawdowns`.
- **Undefined values.** They are NaN, never 0 or infinity. `MetricsReport.undefined` gives the reason for each.
  The sensitivity table has an `undefined` column with the same reasons. Calculations are scaled, or use logarithms, so that
  large finite values do not overflow. Period returns outside the floating-point range raise.
  A dispersion of at most 1e-12 per period counts as zero, because rounding makes constant returns differ slightly.
- **Complete loss.** Total return and CAGR are −1 and the maximum drawdown is 1. Return statistics use the periods
  up to and including the first zero. Engine reports and `compute_metrics(..., allow_recovery=True)` accept
  subsequent recoveries. Periods based on a zero denominator are undefined. Return statistics, turnover and
  exposure summaries stop at the first zero, while total return, CAGR and drawdowns use the full path.
  Standalone input defaults to strict permanent ruin. Downside dispersion scales by maximum shortfall before squaring.
- **Invalid input raises `MetricsInputError`.** This covers missing or non-finite observations, negative values,
  returns below −100%, unordered dates, misaligned rate series, and values that recover from zero. With `calendar=`,
  a dropped session also raises. Without it, a sample of 90 days or more whose average frequency differs from P by
  more than 25% gets a note.
- **Three views of costs (`gross_net_report`).**
  - **Net:** the 1× simulation. This is the portfolio that was actually simulated with costs.
  - **Gross:** the 0× simulation. Cash, share counts and compounding follow its own path.
  - **Attribution:** (V_n + C_n) / V_0 − 1 adds the costs back to the net run. `path_dependence` is the simulated
    gross return minus this figure.
  - `cost_sensitivity` tabulates all scenarios and the drag of each against 0×. Net return usually falls as the
    multiplier rises, but this is not guaranteed: whole-lot rounding and different fills can reverse small gaps.

## Known limitations
- The current register, with the owner's decisions, is in `REMEDIATION_1A_16e67ff.md`.
- Daily bars only. The calendar is basic.
- Corporate actions are limited to cash dividends and splits. There are no spin-offs, mergers, rights issues or
  special distributions.
- Dividend adjustment uses the last available prior close, even across a data gap. Gaps are flagged by the
  quality report.
- Strategies run in-process: accidental look-ahead is prevented, deliberate evasion is not (see "Information boundaries").
- A daily bar confirms a fill only after the session. Fills at the open therefore use knowledge of the whole session to
  bound the feasible quantity. Daily volume cannot establish opening auction liquidity.
- Quality checks are daily-bar heuristics. A defect that looks like ordinary market behaviour (for example a
  small wrong price inside the jump threshold) cannot be detected. Thresholds are configurable and documented,
  not calibrated to a specific market.
- **Backtester scope:**
  - Long-only, with no leverage, short sales, borrow or financing costs, and no interest on cash.
  - Parametric costs only: no market-impact model, queue or order book. Fills are at the open or close with no
    intraday path.
  - Integer lots by default. There is no cash in lieu for fractional shares created by splits.
  - Verified delisting proceeds are credited at the settlement open, although in reality they may arrive later.
  - Unfilled remainders are not carried over.
  - Positions with no price available at decision time are omitted from V_dec. Inspect the recorded price set.
- **Metrics scope:**
  - Flat sessions before the first trade count as observations. They pull volatility, exposure and CAGR towards zero, so
    strategies with different warm-up periods should be compared over the same active window.
  - Hit rate is per period, not per trade.
  - Sharpe and Sortino are point estimates with no correction for autocorrelation, sample length or the number of
    strategies tried. They must not be used to rank many discovered strategies before milestone 1B adds the
    deflated Sharpe, confidence intervals and out-of-sample controls.
  - Calmar uses the whole sample, not the conventional 36 months.
