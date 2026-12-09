# Milestone 1A: design decisions, assumptions and limitations

The scope comes from the frozen `docs/QUANT_MILESTONE_1.md` and `docs/objective_1a.txt`, which are copies of the
orchestrator repository's versions. This file records the decisions made while implementing that scope. It does
not extend it.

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
- **`LookAheadError`.** It is raised when the requested `end` falls after the `as_of` local date, or when any
  matching bar in the requested range exists but is not yet available. An open-ended request returns only
  the knowable bars.

## Corporate actions and adjusted prices (task 1)
- **Inputs.**
  - A split's `value` is the share ratio new/old, effective at the open of `ex_date`.
  - A dividend's `value` is cash per share in the share basis in force on `ex_date`.
  - When a split and a dividend share an ex-date, the dividend is applied first in the price factor, using the
    post-split basis.
- **Backward adjustment.** Bars dated before ex-date e are multiplied as follows:
  - Split ratio r: price × 1/r, volume × r.
  - Dividend D: price × (1 − D/P), where P is the last raw close before e, expressed in e's share basis.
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
  `Provenance` record and, for synthetic data only, `truth`. Sources never fill, drop or repair observations.
- **CSV ingestion is strict.**
  - The input must be UTF-8 with an exact header. Unknown, duplicate or missing columns raise, as do ragged rows.
  - Dates must be `YYYY-MM-DD`. Instants must be ISO 8601 with an explicit offset.
  - Numbers must be plain decimal or exponent notation, or `inf`. Tokens such as `1_000` or ` 1` raise.
    Missing values are an empty field, `NA`, `NaN` or `nan`, and are kept as NaN.
  - Floats are parsed with Python's correctly rounded `float()`, so a `repr` round-trip is exact.
  - Bar availability comes from an `available_at` column or an explicitly declared `publication_lag`. Giving
    both, or neither, raises.
  - Corporate-action announcement times come from `announced_at` or an explicit `action_known_at="ex_date_open"`.
- **Synthetic generation.**
  - The model is geometric Brownian motion in economic terms, with known log returns `r_t`, so that
    (P_t + D_t) × ratio_t / P_{t−1} = exp(r_t) holds exactly. The data include splits, dividends (given as a
    yield on the prior close), listings and delistings.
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
  - Every load re-verifies file hashes, the manifest's file names and the content fingerprint.
- **Measured cross-environment result (2026-12-09).** Ten years, 4 symbols, about 9,500 bars, compared between
  Windows (Python 3.13, numpy 2.5.4, pandas 3.1.1, pyarrow 25) and the sandbox (Python 3.14.4, numpy 2.3.5,
  pandas 2.3.3, pyarrow 23).
  - Identical: structure, symbols, dates, timestamps, volumes and NaN positions. This shows the random draws
    are identical.
  - Prices differ by at most 1.9e-14 relative (up to 156 ulps) because `exp` differs between numpy builds.
    Logical fingerprints and file hashes therefore differ across the two environments.
  - Within one environment the output is byte-identical.
  - Cross-environment equivalence is checked with `compare_logical(rtol=1e-12)` and a golden-value test.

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
    - Only patterns that markets do not produce are `error`. These are a jump reversed by the next return
      (`spike_reversal`), and OHLC frozen at the previous close while volume is reported (`stale_prices`).
  - Frozen prices with zero volume are `no_trading_run` (`warning`): possible illiquidity or a halt, not
    presumed wrong.
  - Zero volume on its own is not reported; zero volume with a price change is a `warning`.
- **Jump threshold.** A jump is |economic log return| > max(0.15, 8 × robust sigma).
  - The return is computed between consecutive valid closes and adjusted for that day's split ratio and
    dividend.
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
    - the bar completing a stale run;
    - the next bar, for a spike reversal;
    - the first later-session data anywhere, for a missing bar;
    - the later of the action's and the prior bar's availability, for dividend checks.
  - Findings that can stop applying have `resolved_at`. Examples are a bar published late (missing until
    published) and a jump explained by a late-announced action.
  - Eligibility at t uses only findings with `known_at <= t < resolved_at`.
  - A test checks that eligibility computed on the full history equals eligibility computed on the data
    available at t. It probes 37 times under a policy that excludes every point-in-time check.
  - Retrospective diagnostics need the whole history: `member_without_data`, `action_without_bars`,
    `membership_non_session`, `calendar_session_no_data` and similar. They have no `known_at`, can stop a run,
    and are refused as `exclude` policies.
  - Evidence that a session is overdue comes only from later sessions. Staggered publication times across
    symbols on the same day are therefore not gaps.
  - Sequence checks assume each symbol's bars are published in date order. A violation is itself reported as
    `availability_out_of_order`.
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

## Known limitations
- Daily bars only. The calendar is basic.
- Corporate actions are limited to cash dividends and splits. There are no spin-offs, mergers, rights issues or
  special distributions.
- Dividend adjustment uses the last available prior close, even across a data gap. Gaps are flagged by the
  quality report.
- Quality checks are daily-bar heuristics. A defect that looks like ordinary market behaviour (for example a
  small wrong price inside the jump threshold) cannot be detected. Thresholds are configurable and documented,
  not calibrated to a specific market.
- Under out-of-order publication, return-based checks use the date-ordered history. Such data is flagged, and
  point-in-time equivalence is guaranteed only for in-order publication.
