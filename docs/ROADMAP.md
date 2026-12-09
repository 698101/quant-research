# Project roadmap

The long-term objective is a general-purpose quantitative research platform. Future AI agents will use it to
discover, develop and validate investment strategies; execution comes later, behind explicit approvals.

| Stage | Scope | Status |
|---|---|---|
| Milestone 1A | Point-in-time data model, sources, quality, backtester, metrics | in progress (`docs/PROGRESS.md`) |
| Milestone 1B | Splits and embargo, deflated Sharpe, placebo and bootstrap, baselines, reproducible validation report | specified, frozen |
| Milestone 2+ | Portfolio construction, risk model, position limits, drawdown controls | not started |
| Later | Broker integration (paper first), see below | proposed, **not authorised** |

## Proposed brokerage integration: Interactive Brokers (recorded 2026-12-09)

The owner has an IBKR paper (sandbox) account. IBKR is the **proposed** first brokerage and paper-trading
integration. Before any design work, these must be verified:
- account permissions;
- API availability (TWS API or IB Gateway);
- market-data licensing and subscriptions.

**Not authorised now:**
- implementation;
- account connections or credential access;
- paid data subscriptions;
- live or paper orders;
- any expenditure.

### Scope to accommodate later
- **Connectivity:** TWS API and IB Gateway.
- **Market data:** historical OHLCV ingestion, plus live and delayed data.
- **Instruments:** instrument and contract identification.
- **Trading:**
  - paper order execution;
  - order status and fill monitoring;
  - portfolio positions and account balances.
- **Control:** reconciliation and transaction-cost analysis.
- **Environment separation:** strict separation between paper and live trading.

### Architectural constraints (binding on Milestone 1A design)
1. **Independence.** The research engine (`qr`) never imports broker code.
   - Broker integrations live in a separate package (for example `integrations/ibkr/`) and depend on `qr`,
     never the reverse.
   - Replacing IBKR must not touch `qr`.
2. **Historical data enters through `PriceSource`.**
   - A future IBKR adapter implements `PriceSource` and returns the same canonical `SourceData`.
   - That means raw executable prices, explicit corporate actions with announcement times, and an
     `available_at` no earlier than the session close (or the adapter's documented receipt time).
   - Vendor-adjusted series (for example IBKR's adjusted-last bars) are not point-in-time and must not be
     stored as raw prices.
   - Provenance records the request: contract identifier, bar type, regular-hours flag, request time and
     data-licence tag.
3. **Live and delayed data are a separate streaming interface.**
   - They are not `PriceSource`, which is batch and point-in-time.
   - Delayed data are labelled as delayed with their delay. They are never mixed silently with real-time
     data.
4. **Instrument identity.**
   - `qr` currently keys data by `symbol`. A later security master will map internal instrument identifiers to
     external ones, such as IBKR contract IDs, exchange and currency.
   - Broker identifiers never leak into research logic.
5. **Execution is behind a broker-neutral interface.**
   - Orders, statuses, fills, positions and balances have IBKR as one implementation.
   - Paper and live use separate configurations, credentials, ports and processes.
   - The environment is asserted at connection time (for example, a paper account identity is required for
     paper) and fails closed on mismatch.
   - Live trading requires a separate, explicit owner approval and a later milestone. The orchestrator
     already denies live-trading code.
6. **Credentials.**
   - Credentials are never stored in research repositories, configs, caches or logs.
   - Agents never read them.
   - The owner supplies them at run time.
7. **Data licensing gate.**
   - Before IBKR-sourced data is exposed to external AI models or used for model training, the owner verifies
     the licence terms.
   - Data carries a licence tag in provenance so that this gate can be enforced.
8. **Transaction-cost analysis and reconciliation.**
   - Paper fills will be reconciled against orders and positions.
   - They will also be compared with the backtester's parametric cost model (A6), to calibrate commission,
     spread and slippage assumptions.

Milestone 1A already satisfies the parts of constraints 1 and 2 that matter now: `qr` has no broker code, and
`PriceSource` is provider-neutral with provenance. Nothing else is implemented ahead of scope.
