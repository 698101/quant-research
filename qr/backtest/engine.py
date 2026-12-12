"""Daily backtesting engine (task 4; acceptance criteria A2, A3, A5 and A6).

Strategy-agnostic and broker-independent. A run takes validated `MarketData` and targets, given either as a frame
of target weights or shares per decision date, or as a callable that receives a point-in-time `DecisionContext`
and returns target weights. It produces a fully audited `BacktestResult`.

Timeline of each session i (instants in UTC):
  open(i)   1. splits with ex_date i: shares x ratio, average cost / ratio (no P&L)
            2. dividends with ex_date i: cash += shares (after a same-day split) x D, once
            3. delisting settlements due at i (the first session after the last listed session)
            4. execution of orders decided at session i-1, if `execution="next_open"`
  close(i)  5. execution of orders decided at session i-1, if `execution="next_close"`
            6. mark to market at raw closes; accounting identity verified
  close(i) + decision_lag
            7. decision: targets become orders for session i+1

Information rules:
- Decisions see only bars with available_at <= decision_time. They use the latest such raw close in the current
  share basis, quality eligibility at decision_time and membership on that date.
- The execution day's close, volume, high and low are never used to decide or size an order. The volume cap uses
  the decision bar's volume.
- Fills and valuation use raw prices. Adjusted prices are available to strategies only through `ctx.view`.

Order handling (deterministic): sells execute before buys, symbols in sorted order. An order is cancelled
(`unfilled`) if the execution bar is missing or its price is not finite and positive. It is clipped (`partial`)
by the volume cap or by available cash. Unfilled remainders are not carried over; the next decision re-targets.
Long-only, no leverage and no negative cash in this milestone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from ..data.calendar import to_session_date
from ..data.model import MarketData, PointInTimeView, validate_membership
from ..data.quality import QualityDecision, QualityPolicy, assess
from ..data.sources import content_fingerprint


class BacktestError(ValueError):
    """Invalid inputs or configuration."""


class AccountingError(AssertionError):
    """An accounting invariant was violated (a bug, never a data problem)."""


# =========================================================================== configuration

@dataclass(frozen=True)
class DelistingPolicy:
    """Proceeds per share for a delisted position without verified proceeds.

    method="last_close":  the last valid raw close (the frozen milestone assumption; always flagged as assumed)
    method="recovery":    recovery_fraction x the last valid raw close (0.0 = bankruptcy, total loss)
    Verified proceeds supplied in `delistings` always take precedence and are not flagged.
    """
    method: str = "last_close"
    recovery_fraction: float = 1.0

    def __post_init__(self):
        if self.method not in ("last_close", "recovery"):
            raise BacktestError("delisting method must be 'last_close' or 'recovery'")
        if not 0.0 <= self.recovery_fraction <= 1.0:
            raise BacktestError("recovery_fraction must be in [0, 1]")
        if self.method == "last_close" and self.recovery_fraction != 1.0:
            raise BacktestError("recovery_fraction applies only to method='recovery'")

    def proceeds(self, last_close: float) -> float:
        return last_close * (1.0 if self.method == "last_close" else self.recovery_fraction)

    @property
    def label(self) -> str:
        return "assumed: last close" if self.method == "last_close" else \
            f"assumed: {self.recovery_fraction:g} x last close"


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 1_000_000.0
    execution: str = "next_open"              # or "next_close"
    decision_lag: str = "0min"                # decision_time = session close + lag
    commission_bps: float = 0.0               # of traded notional
    commission_per_share: float = 0.0
    commission_min: float = 0.0               # per order with a fill
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0
    cost_multiplier: float = 1.0              # 2.0 and 3.0 for cost-sensitivity scenarios
    participation_cap: float | None = None    # max fill as a fraction of the decision bar's volume
    lot_size: float = 1.0                     # shares traded in multiples of this
    ineligible_action: str = "exit"           # held ineligible symbols: "exit" (target 0) or "hold"
    allow_static_universe: bool = False
    delisting: DelistingPolicy = DelistingPolicy()
    accounting_tolerance: float = 1e-9        # relative tolerance of the daily identity checks

    def __post_init__(self):
        if not (math.isfinite(self.initial_cash) and self.initial_cash > 0):
            raise BacktestError("initial_cash must be positive")
        if self.execution not in ("next_open", "next_close"):
            raise BacktestError("execution must be 'next_open' or 'next_close'")
        if pd.Timedelta(self.decision_lag) < pd.Timedelta(0):
            raise BacktestError("decision_lag cannot be negative")
        for name in ("commission_bps", "commission_per_share", "commission_min", "half_spread_bps",
                     "slippage_bps", "cost_multiplier"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise BacktestError(f"{name} must be finite and non-negative")
        if self.participation_cap is not None and not 0 < self.participation_cap <= 1:
            raise BacktestError("participation_cap must be in (0, 1]")
        if not (math.isfinite(self.lot_size) and self.lot_size > 0):
            raise BacktestError("lot_size must be positive")
        if self.ineligible_action not in ("exit", "hold"):
            raise BacktestError("ineligible_action must be 'exit' or 'hold'")

    def costs(self, qty: float, price: float) -> tuple[float, float, float]:
        """(commission, half-spread, slippage) in cash for a fill of |qty| shares at raw price `price`."""
        q = abs(qty)
        if q == 0:
            return 0.0, 0.0, 0.0
        notional = q * price
        m = self.cost_multiplier
        commission = max(self.commission_min, self.commission_per_share * q + notional * self.commission_bps / 1e4)
        return commission * m, notional * self.half_spread_bps / 1e4 * m, notional * self.slippage_bps / 1e4 * m


# =========================================================================== decision context

@dataclass
class DecisionContext:
    """Everything a strategy may use at a decision. `view` is the point-in-time market data view."""
    date: pd.Timestamp
    decision_time: pd.Timestamp
    eligible: tuple
    positions: dict          # symbol -> shares currently held (current share basis)
    cash: float
    value: float             # portfolio value at decision prices
    prices: dict             # symbol -> latest raw close available at decision_time (current share basis)
    _data: MarketData = field(repr=False, default=None)
    _view: PointInTimeView | None = field(repr=False, default=None)

    @property
    def view(self) -> PointInTimeView:
        if self._view is None:
            self._view = self._data.as_of(self.decision_time)
        return self._view


Strategy = Callable[[DecisionContext], "Mapping[str, float] | pd.Series | None"]


# =========================================================================== result

@dataclass(frozen=True)
class BacktestResult:
    # daily, per session: value, cost_addback_value, cash, holdings, costs, dividends, P&L, turnover, exposure,
    # net_return. cost_addback_value = value + cumulative costs is an accounting attribution, NOT a cost-free
    # portfolio; the zero-cost portfolio is an independent simulation (run_cost_scenarios, multiplier 0).
    daily: pd.DataFrame
    positions: pd.DataFrame      # shares held at each close (session x symbol)
    orders: pd.DataFrame         # every order with decision_time, execution_time, status and reason
    trades: pd.DataFrame         # every fill with raw price and cost breakdown
    events: pd.DataFrame         # splits, dividends and delisting settlements applied to the portfolio
    assumptions: tuple           # assumptions that affect the result and must be reported
    config: BacktestConfig
    survivorship: str


# =========================================================================== engine

def _floor_lot(x: float, lot: float) -> float:
    if x <= 0:
        return 0.0
    return math.floor(x / lot + 1e-9) * lot


def _valid(p) -> bool:
    return bool(np.isfinite(p) and p > 0)


class _Market:
    """Session x symbol matrices of the raw data (no look-ahead logic here: callers apply availability)."""

    def __init__(self, data: MarketData, symbols: list[str], sessions: pd.DatetimeIndex):
        bars = data.full_history()
        actions = data.all_actions()
        pos = {d: i for i, d in enumerate(sessions)}
        col = {s: j for j, s in enumerate(symbols)}
        off = bars.loc[~bars["date"].isin(pos)]
        if len(off):
            raise BacktestError(f"{len(off)} bars are not on calendar sessions (e.g. {off.iloc[0]['symbol']} "
                                f"{off.iloc[0]['date'].date()}); fix the calendar or remove them explicitly")
        shape = (len(sessions), len(symbols))
        self.open = np.full(shape, np.nan)
        self.close = np.full(shape, np.nan)
        self.volume = np.full(shape, np.nan)
        self.avail = np.full(shape, np.iinfo("int64").max, dtype="int64")
        self.has_bar = np.zeros(shape, dtype=bool)
        r = bars["date"].map(pos).to_numpy()
        c = bars["symbol"].map(col).to_numpy()
        self.open[r, c] = bars["open"].to_numpy()
        self.close[r, c] = bars["close"].to_numpy()
        self.volume[r, c] = bars["volume"].to_numpy()
        self.avail[r, c] = bars["available_at"].dt.tz_convert(None).to_numpy("datetime64[ns]").view("int64")
        self.has_bar[r, c] = True
        self.split = np.ones(shape)
        self.dividend = np.zeros(shape)
        for a in actions.itertuples():
            if a.symbol not in col or a.ex_date < sessions[0] or a.ex_date > sessions[-1]:
                continue
            if a.ex_date not in pos:
                raise BacktestError(f"corporate action {a.symbol} {a.kind} ex_date {a.ex_date.date()} is not a session")
            if a.kind == "split":
                self.split[pos[a.ex_date], col[a.symbol]] = a.value
            else:
                self.dividend[pos[a.ex_date], col[a.symbol]] = a.value
        self.basis = np.cumprod(self.split, axis=0)  # share-basis factor; price_j in basis i = price_j / (b_i / b_j)

    def decision_price(self, i: int, s: int, t_ns: int):
        """Latest valid raw close available at t (row <= i), converted to the share basis of session i,
        with its volume in the same basis. Returns (price, volume) or (nan, nan)."""
        for j in range(i, -1, -1):
            if self.has_bar[j, s] and self.avail[j, s] <= t_ns and _valid(self.close[j, s]):
                f = self.basis[i, s] / self.basis[j, s]
                return self.close[j, s] / f, self.volume[j, s] * f
        return np.nan, np.nan


def _delisting_schedule(symbols, sessions, membership, delistings, market: _Market) -> dict:
    """symbol index -> (settlement session index, verified proceeds or None, last session index)."""
    col = {s: j for j, s in enumerate(symbols)}
    pos = {d: i for i, d in enumerate(sessions)}
    out = {}
    if membership is not None:
        for sym, rows in membership.groupby("symbol", sort=True):
            if sym not in col:
                continue
            last = rows.iloc[-1]
            if pd.isna(last["end_date"]) or last["end_date"] >= sessions[-1]:
                continue
            end = last["end_date"]
            li = int(np.searchsorted(sessions, end, side="right")) - 1
            if li < 0 or market.has_bar[li + 1:, col[sym]].any():
                continue  # bars continue after the membership end: an index exit, not a delisting
            out[col[sym]] = (li + 1, None, li)
    if delistings is not None:
        need = {"symbol", "last_date", "proceeds_per_share"}
        if set(delistings.columns) != need:
            raise BacktestError(f"delistings columns must be {sorted(need)}")
        for r in delistings.itertuples():
            if r.symbol not in col:
                continue
            last_date = to_session_date(r.last_date)
            if last_date not in pos:
                raise BacktestError(f"delisting last_date {last_date.date()} is not a session")
            proceeds = None if pd.isna(r.proceeds_per_share) else float(r.proceeds_per_share)
            if proceeds is not None and not (math.isfinite(proceeds) and proceeds >= 0):
                raise BacktestError("verified proceeds_per_share must be finite and non-negative")
            li = pos[last_date]
            if market.has_bar[li + 1:, col[r.symbol]].any():
                raise BacktestError(f"{r.symbol} has bars after its delisting date {last_date.date()}")
            out[col[r.symbol]] = (li + 1, proceeds, li)
    return out


def run_backtest(data: MarketData, targets, config: BacktestConfig | None = None, *,
                 membership: pd.DataFrame | None = None, quality: QualityDecision | None = None,
                 delistings: pd.DataFrame | None = None, target_kind: str = "weights") -> BacktestResult:
    """Run a daily backtest.

    targets: a DataFrame (index: decision session dates; columns: symbols; one row = the complete target
             portfolio, symbols absent from the columns = 0) of weights (`target_kind="weights"`, each >= 0 and
             summing to <= 1) or shares (`target_kind="shares"`); or a Strategy callable returning target
             weights (or None for no rebalance) for each session.
    quality: a QualityDecision for exactly this data. If omitted, the data is assessed with the default policy.
             Stop findings refuse the run; excluded or non-member symbols are ineligible at decision time.
    delistings: optional verified delistings (symbol, last_date, proceeds_per_share; NaN proceeds = unknown).
    """
    cfg = config or BacktestConfig()
    if target_kind not in ("weights", "shares"):
        raise BacktestError("target_kind must be 'weights' or 'shares'")
    cal = data.calendar
    bars = data.full_history()
    actions = data.all_actions()
    membership = validate_membership(membership)
    if quality is None:
        quality = assess(bars, actions, membership, calendar=cal).apply(
            QualityPolicy(allow_static_universe=cfg.allow_static_universe))
    elif quality.report.input_fingerprint != content_fingerprint(bars, actions, membership):
        raise BacktestError("the quality decision was computed for different data")
    quality.raise_on_stop()
    if len(bars) == 0:
        raise BacktestError("no bars")

    symbols = sorted(set(bars["symbol"]) | (set(membership["symbol"]) if membership is not None else set()))
    sessions = cal.sessions(bars["date"].min(), bars["date"].max())
    market = _Market(data, symbols, sessions)
    col = {s: j for j, s in enumerate(symbols)}
    S, D = len(symbols), len(sessions)
    opens = cal.session_opens(sessions)
    closes = cal.session_closes(sessions)
    lag = pd.Timedelta(cfg.decision_lag)
    decision_times = closes + lag
    exec_times = opens if cfg.execution == "next_open" else closes
    if D > 1 and (exec_times[1:] <= decision_times[:-1]).any():
        raise BacktestError("execution would be at or before the decision time; reduce decision_lag")
    delist = _delisting_schedule(symbols, sessions, membership, delistings, market)

    schedule = None
    if not callable(targets):
        schedule = _validate_targets(targets, sessions, col, target_kind)

    cash = cfg.initial_cash
    shares = np.zeros(S)
    avg_cost = np.zeros(S)
    last_mark = np.full(S, np.nan)
    settled = np.zeros(S, dtype=bool)
    realized = dividends = costs = 0.0
    prev_value = cfg.initial_cash
    pending: list[dict] = []
    daily, pos_rows, orders, trades, events = [], [], [], [], []
    assumptions = set()
    if quality.survivorship != "point-in-time universe":
        assumptions.add("static universe: BIASED (no point-in-time membership)")

    def check_identity(i, value, holdings):
        unreal = float(np.sum(shares * (np.where(shares > 0, last_mark, 0.0) - avg_cost)))
        lhs = value - cfg.initial_cash
        rhs = realized + unreal + dividends - costs
        tol = cfg.accounting_tolerance * max(1.0, abs(value), cfg.initial_cash)
        if abs(lhs - rhs) > tol or cash < -tol or (shares < -1e-12).any():
            raise AccountingError(f"session {sessions[i].date()}: value change {lhs!r} != P&L {rhs!r} "
                                  f"(cash {cash!r})")
        return unreal

    for i in range(D):
        day_notional = 0.0
        # ---- 1-2. corporate actions at the open
        for s in np.flatnonzero(market.split[i] != 1.0):
            r = market.split[i, s]
            if shares[s] > 0:
                events.append({"time": opens[i], "symbol": symbols[s], "kind": "split", "value": r,
                               "shares_before": shares[s], "shares_after": shares[s] * r, "cash": 0.0})
            shares[s] *= r
            avg_cost[s] /= r
            last_mark[s] /= r
            for o in pending:
                if o["s"] == s:
                    o["target"] *= r
                    o["ref_volume"] *= r
        for s in np.flatnonzero(market.dividend[i] != 0.0):
            if shares[s] > 0:
                amount = shares[s] * market.dividend[i, s]
                cash += amount
                dividends += amount
                events.append({"time": opens[i], "symbol": symbols[s], "kind": "dividend",
                               "value": market.dividend[i, s], "shares_before": shares[s],
                               "shares_after": shares[s], "cash": amount})
        # ---- 3. delisting settlements
        for s, (settle_i, verified, last_i) in delist.items():
            if settle_i != i or settled[s]:
                continue
            settled[s] = True
            pending = [o for o in pending if o["s"] != s or _cancel(o, orders, "delisted")]
            if shares[s] <= 0:
                continue
            if verified is not None:
                per_share, source = verified, "verified proceeds"
            else:
                if not _valid(last_mark[s]):
                    raise BacktestError(f"{symbols[s]}: no valid last close to value the delisted position")
                per_share, source = cfg.delisting.proceeds(last_mark[s]), cfg.delisting.label
                assumptions.add(f"delisting proceeds {source}")
            amount = shares[s] * per_share
            realized += (per_share - avg_cost[s]) * shares[s]
            cash += amount
            events.append({"time": opens[i], "symbol": symbols[s], "kind": "delisting", "value": per_share,
                           "shares_before": shares[s], "shares_after": 0.0, "cash": amount, "source": source,
                           "last_session": sessions[last_i]})
            shares[s] = 0.0
            avg_cost[s] = 0.0
        # ---- 4-5. execution
        if pending:
            price_row = market.open[i] if cfg.execution == "next_open" else market.close[i]
            fills, cash, realized, costs, day_notional = _execute(
                pending, price_row, market.has_bar[i], exec_times[i], cfg, symbols, shares, avg_cost, cash,
                realized, costs, orders, trades)
            for s, p in fills:
                if not _valid(last_mark[s]) or cfg.execution == "next_open":
                    last_mark[s] = p  # until today's close, the latest observed trade price
            pending = []
        # ---- 6. mark to market at the close
        valid_close = market.has_bar[i] & np.isfinite(market.close[i]) & (market.close[i] > 0)
        last_mark = np.where(valid_close, market.close[i], last_mark)
        held = shares > 0
        if (held & ~np.isfinite(last_mark)).any():
            raise AccountingError("a held position has no valuation price")
        stale = held & ~valid_close
        holdings = float(np.sum(np.where(held, shares * last_mark, 0.0)))
        value = cash + holdings
        unreal = check_identity(i, value, holdings)
        # Ratios with a zero denominator (only possible after a complete capital loss) are undefined: NaN.
        daily.append({"date": sessions[i], "value": value, "cost_addback_value": value + costs, "cash": cash,
                      "holdings": holdings, "cum_costs": costs, "cum_dividends": dividends,
                      "realized_pnl": realized, "unrealized_pnl": unreal, "traded_notional": day_notional,
                      "turnover": day_notional / prev_value if prev_value > 0 else np.nan,
                      "gross_exposure": holdings / value if value > 0 else np.nan,
                      "net_exposure": holdings / value if value > 0 else np.nan,
                      "stale_positions": int(stale.sum())})
        if stale.any():
            assumptions.add("held positions valued at their last available close on days without a valid close")
        pos_rows.append(shares.copy())
        prev_value = value
        # ---- 7. decision
        t_dec = decision_times[i]
        exec_t = exec_times[i + 1] if i + 1 < D else pd.NaT
        if schedule is not None and sessions[i] not in schedule:
            # no new targets, but holdings that became ineligible are still exited (risk control)
            if cfg.ineligible_action == "exit" and held.any():
                elig = set(quality.eligible_symbols(t_dec))
                pending = _forced_exits(shares, elig, symbols, settled, t_dec, exec_t, market, i)
                if i + 1 >= D:
                    pending = [o for o in pending if _cancel(o, orders, "no execution session")]
            continue
        t_ns = t_dec.value
        dec_px = np.full(S, np.nan)
        dec_vol = np.full(S, np.nan)
        for s in range(S):
            if not settled[s]:
                dec_px[s], dec_vol[s] = market.decision_price(i, s, t_ns)
        known = held & np.isfinite(dec_px)
        if (held & ~np.isfinite(dec_px)).any():
            assumptions.add("decision value excludes positions with no price available at decision time")
        v_dec = cash + float(np.sum(shares[known] * dec_px[known]))
        elig = set(quality.eligible_symbols(t_dec))
        if schedule is not None:
            raw = schedule[sessions[i]]
        else:
            ctx = DecisionContext(sessions[i], t_dec, tuple(sorted(elig)),
                                  {symbols[s]: shares[s] for s in np.flatnonzero(held)}, cash, v_dec,
                                  {symbols[s]: dec_px[s] for s in range(S) if np.isfinite(dec_px[s])}, data)
            out = targets(ctx)
            if out is None:
                if cfg.ineligible_action == "exit":
                    pending = _forced_exits(shares, elig, symbols, settled, t_dec, exec_t, market, i)
                    if i + 1 >= D:
                        pending = [o for o in pending if _cancel(o, orders, "no execution session")]
                continue
            raw = _validate_row(pd.Series(out, dtype="float64"), col, "weights")
        exec_i = i + 1
        pending = _orders_for(raw, target_kind if schedule is not None else "weights", v_dec, dec_px, dec_vol,
                              shares, elig, symbols, settled, cfg, t_dec,
                              exec_times[exec_i] if exec_i < D else pd.NaT, orders)
        if exec_i >= D:
            for o in pending:
                _cancel(o, orders, "no execution session")
            pending = []

    daily_df = pd.DataFrame(daily).set_index("date")
    prev = np.concatenate([[cfg.initial_cash], daily_df["value"].to_numpy()[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_df["net_return"] = np.where(prev > 0, daily_df["value"].to_numpy() / prev - 1, np.nan)
    positions = pd.DataFrame(np.array(pos_rows), index=sessions, columns=symbols)
    return BacktestResult(daily=daily_df, positions=positions, orders=_frame(orders, ORDER_COLUMNS),
                          trades=_frame(trades, TRADE_COLUMNS), events=_frame(events, EVENT_COLUMNS),
                          assumptions=tuple(sorted(assumptions)), config=cfg, survivorship=quality.survivorship)


ORDER_COLUMNS = ("decision_time", "execution_time", "symbol", "target", "requested", "filled", "status", "reason")
TRADE_COLUMNS = ("decision_time", "execution_time", "symbol", "quantity", "price", "notional", "commission",
                 "spread_cost", "slippage_cost", "total_cost")
EVENT_COLUMNS = ("time", "symbol", "kind", "value", "shares_before", "shares_after", "cash", "source",
                 "last_session")


def _frame(rows, columns) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(columns))


def _validate_row(row: pd.Series, col: dict, kind: str) -> np.ndarray:
    unknown = [s for s in row.index if s not in col]
    if unknown:
        raise BacktestError(f"targets for unknown symbols {unknown}")
    v = np.zeros(len(col))
    for s, x in row.items():
        v[col[s]] = x
    if not np.isfinite(v).all() or (v < 0).any():
        raise BacktestError("targets must be finite and non-negative (long-only; NaN is not allowed)")
    if kind == "weights" and v.sum() > 1.0 + 1e-9:
        raise BacktestError(f"target weights sum to {v.sum()!r} > 1 (no leverage)")
    return v


def _validate_targets(targets, sessions, col, kind) -> dict:
    if not isinstance(targets, pd.DataFrame):
        raise BacktestError("targets must be a DataFrame or a callable")
    out = {}
    valid = set(sessions)
    for d, row in targets.iterrows():
        d = to_session_date(d)
        if d not in valid:
            raise BacktestError(f"target date {d.date()} is not a session in the data range")
        if d in out:
            raise BacktestError(f"duplicate target date {d.date()}")
        out[d] = _validate_row(row.astype("float64"), col, kind)
    return out


def _cancel(o: dict, orders: list, reason: str) -> bool:
    orders.append({**o["record"], "filled": 0.0, "status": "unfilled", "reason": _reason(o, reason)})
    return False


def _reason(o: dict, extra: str) -> str:
    base = o["record"].get("reason", "")
    return "; ".join(x for x in (base, extra) if x)


def _forced_exits(shares, elig, symbols, settled, t_dec, t_exec, market: _Market, i: int) -> list:
    out = []
    for s, sym in enumerate(symbols):
        if shares[s] > 0 and not settled[s] and sym not in elig:
            record = {"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": 0.0,
                      "requested": -shares[s], "reason": "ineligible: exit"}
            ref_volume = market.decision_price(i, s, t_dec.value)[1]  # decision-time volume, as for any order
            out.append({"s": s, "target": 0.0, "ref_volume": ref_volume, "record": record})
    return out


def _orders_for(target_vec, kind, v_dec, dec_px, dec_vol, shares, elig, symbols, settled, cfg, t_dec, t_exec,
                orders) -> list:
    pending = []
    for s, sym in enumerate(symbols):
        if settled[s]:
            continue
        current = shares[s]
        want = target_vec[s]
        reason = ""
        if sym not in elig:
            if want > 0 and current == 0:
                orders.append({"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": want,
                               "requested": 0.0, "filled": 0.0, "status": "rejected", "reason": "ineligible"})
                continue
            if cfg.ineligible_action == "hold":
                continue
            want, reason = 0.0, "ineligible: exit"
            target_shares = 0.0
        elif kind == "shares":
            target_shares = _floor_lot(want, cfg.lot_size)
        elif want == 0:
            target_shares = 0.0
        elif not _valid(dec_px[s]):
            orders.append({"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": want,
                           "requested": 0.0, "filled": 0.0, "status": "rejected", "reason": "no decision price"})
            continue
        else:
            target_shares = _floor_lot(want * v_dec / dec_px[s], cfg.lot_size)
        qty = target_shares - current
        if qty == 0:
            continue
        record = {"decision_time": t_dec, "execution_time": t_exec, "symbol": sym, "target": target_shares,
                  "requested": qty, "reason": reason}
        pending.append({"s": s, "target": target_shares, "ref_volume": dec_vol[s], "record": record})
    return pending


def _execute(pending, price_row, has_bar, t_exec, cfg, symbols, shares, avg_cost, cash, realized, costs,
             orders, trades):
    fills = []
    notional_total = 0.0
    sells, buys = [], []
    for o in sorted(pending, key=lambda o: o["s"]):
        s = o["s"]
        qty = o["target"] - shares[s]  # re-derived after any split at this open
        o["record"]["requested"] = qty
        p = price_row[s]
        if not has_bar[s] or not _valid(p):
            _cancel(o, orders, "no execution price")
            continue
        limit = abs(qty)
        reason = ""
        if cfg.participation_cap is not None:
            vol = o["ref_volume"]
            cap = _floor_lot(cfg.participation_cap * vol, cfg.lot_size) if np.isfinite(vol) and vol > 0 else 0.0
            if cap < limit:
                limit, reason = cap, "volume cap"
        if limit == 0:
            _cancel(o, orders, reason or "zero quantity")
            continue
        (sells if qty < 0 else buys).append([o, s, p, limit, reason])

    def fill(o, s, p, q, reason, signed):
        nonlocal cash, realized, costs, notional_total
        com, spr, slp = cfg.costs(q, p)
        total = com + spr + slp
        if signed < 0:
            realized += (p - avg_cost[s]) * q
            shares[s] -= q
            if shares[s] <= 1e-12:
                shares[s], avg_cost[s] = 0.0, 0.0
            cash += q * p - total
        else:
            avg_cost[s] = (avg_cost[s] * shares[s] + p * q) / (shares[s] + q)
            shares[s] += q
            cash -= q * p + total
        costs += total
        notional_total += q * p
        requested = abs(o["record"]["requested"])
        status = "filled" if q >= requested - 1e-12 else "partial"
        orders.append({**o["record"], "filled": signed * q, "status": status, "reason": _reason(o, reason)})
        trades.append({"decision_time": o["record"]["decision_time"], "execution_time": t_exec,
                       "symbol": symbols[s], "quantity": signed * q, "price": p, "notional": q * p,
                       "commission": com, "spread_cost": spr, "slippage_cost": slp, "total_cost": total})
        fills.append((s, p))

    for o, s, p, q, reason in sells:
        if sum(cfg.costs(q, p)) > q * p + cash:
            _cancel(o, orders, "costs exceed proceeds and cash")
            continue
        fill(o, s, p, q, reason, -1)

    def need(q, p):
        return q * p + sum(cfg.costs(q, p)) if q > 0 else 0.0

    if buys:
        qs = [b[3] for b in buys]
        total = sum(need(q, b[2]) for q, b in zip(qs, buys))
        if total > cash:
            k = max(cash, 0.0) / total
            qs = [_floor_lot(q * k, cfg.lot_size) for q in qs]
            while sum(need(q, b[2]) for q, b in zip(qs, buys)) > cash and any(q > 0 for q in qs):
                j = max(range(len(qs)), key=lambda n: (qs[n] * buys[n][2], -n))
                qs[j] = max(0.0, qs[j] - cfg.lot_size)
            for b, q in zip(buys, qs):
                if q < b[3]:
                    b[4] = "insufficient cash"
                b[3] = q
        for o, s, p, q, reason in buys:
            if q <= 0:
                _cancel(o, orders, reason or "insufficient cash")
                continue
            fill(o, s, p, q, reason, +1)
    return fills, cash, realized, costs, notional_total


def run_cost_scenarios(data: MarketData, targets, config: BacktestConfig | None = None,
                       multipliers=(0.0, 1.0, 2.0, 3.0), **kwargs) -> dict:
    """Independent full re-simulations with transaction costs scaled by each multiplier (A6 cost sensitivity).

    Each scenario starts from the initial cash, so cash, position sizes, cash-constrained fills and compounding
    follow that scenario's own cost path. Multiplier 0 is the zero-cost (gross) portfolio.
    """
    cfg = config or BacktestConfig()
    from dataclasses import replace
    return {m: run_backtest(data, targets, replace(cfg, cost_multiplier=float(m)), **kwargs) for m in multipliers}
