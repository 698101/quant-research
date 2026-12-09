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

## Known limitations
- Daily bars only. The calendar is basic.
- Corporate actions are limited to cash dividends and splits. There are no spin-offs, mergers, rights issues or
  special distributions.
- Dividend adjustment uses the last available prior close, even across a data gap. Gaps are flagged by the
  quality report.
